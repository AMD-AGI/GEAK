#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""Generate a self-contained GEAK task dir for an ONNX-Runtime EP kernel.

Reads tools/ep_op_registry.yaml, vendors a COPY of the op's kernel .hip (the
editable optimization surface) plus the oracle the registry row names (fast
hipcc harness, numeric ONNX-vs-CPU framework, or a selfcheck template), and
emits a task dir GEAK can drive via mode=optimize with zero JS changes.

Usage:
  python3 tools/gen_ep_task.py --op matmul_nbits_fast --arch gfx1151 \
      --ep-repo <hip-ep-2bit-fpzp checkout> \
      --out examples/tasks/hip_ep_matmul_nbits_fast

  python3 tools/gen_ep_task.py --op matmul_nbits --arch gfx1151 \
      --ep-repo <hip-ep checkout> --ep-dll <install>/lib/libhipgpu.so \
      --ep-option config_file=<install>/bin/morphizen_config.json \
      --ep-kernel-lib <build>/lib/Runtime/Kernels/libcustom_kernels_gfx1151.so \
      --ep-build-cmd "cmake --build <build> --target custom_kernels_gfx1151" \
      --out examples/tasks/hip_ep_matmul_nbits

  (layer_norm takes the same flags.)

  python3 tools/gen_ep_task.py --op layernorm_selfcheck --arch gfx950 \
      --out /tmp/hip_ep_layernorm_selfcheck
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import ep_abi
import ep_routing
import yaml

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
GEAK_ROOT = os.path.dirname(TOOLS_DIR)
REGISTRY = os.path.join(TOOLS_DIR, "ep_op_registry.yaml")
RUNNER_SRC = os.path.join(TOOLS_DIR, "ep_task_runner.py")
ABI_SRC = os.path.join(TOOLS_DIR, "ep_abi.py")
ROUTING_SRC = os.path.join(TOOLS_DIR, "ep_routing.py")
PERF_DRIVER_SRC = os.path.join(TOOLS_DIR, "ep_perf_driver.py")
GROUP_MAX_SEGMENTS = 4  # ep_perf_driver.GROUP_MAX_SEGMENTS
DEFAULT_UPSTREAM_REF = "origin/main"

# Named shape presets. (M, K, N, gs, no_zeros). K must be % 32 == 0 for the
# matmul_nbits fast path. Covers prefill (M>=16 -> WMMA) + decode (M=1 -> GEMV),
# with and without zero points.
SHAPE_PRESETS = {
    "matmul_nbits_default": [
        {"M": 128, "K": 2880, "N": 2880, "gs": 128, "no_zeros": False},   # prefill WMMA + zp
        {"M": 128, "K": 2880, "N": 5120, "gs": 128, "no_zeros": True},    # prefill WMMA no-zp
        {"M": 1,   "K": 2880, "N": 2880, "gs": 128, "no_zeros": False},   # decode GEMV + zp
        {"M": 1,   "K": 2880, "N": 5120, "gs": 128, "no_zeros": True},    # decode GEMV no-zp
    ],
    "numeric_default": [],  # numeric oracle drives its own shapes from the pytest file
    "layernorm_default": [
        {"M": 4096, "N": 2880, "iters": 50},   # prefill-ish batch
        {"M": 8192, "N": 4096, "iters": 50},   # larger batch
        {"M": 2048, "N": 8192, "iters": 50},   # wide rows
    ],
}

TEMPLATES_DIR = os.path.join(TOOLS_DIR, "selfcheck_templates")

# Registry fields each oracle needs, beyond the common ones.
ORACLE_FIELDS = {
    "fast": ("kernel_hip", "fast_harness", "shapes_preset"),
    "numeric": ("kernel_hip", "numeric_test"),
    "selfcheck": ("template", "kernel_hip", "test_cpp", "shapes_preset"),
}
COMMON_FIELDS = ("op", "oracle", "entry_points", "frozen_symbols", "arches")


def load_registry():
    with open(REGISTRY) as f:
        return yaml.safe_load(f)


def find_op(reg, op):
    for row in reg["ops"]:
        if row["op"] == op:
            return row
    sys.exit(f"op '{op}' not found in {REGISTRY}. Known: {[r['op'] for r in reg['ops']]}")


def validate_row(row):
    oracle = row.get("oracle")
    if oracle not in ORACLE_FIELDS:
        sys.exit(f"op '{row.get('op')}': unknown oracle '{oracle}' in {REGISTRY}; "
                 f"expected one of {sorted(ORACLE_FIELDS)}")
    missing = [k for k in COMMON_FIELDS + ORACLE_FIELDS[oracle] if k not in row]
    if missing:
        sys.exit(f"op '{row['op']}' ({oracle} oracle) is missing registry fields: {missing}")
    if "shapes_preset" in row and row["shapes_preset"] not in SHAPE_PRESETS:
        sys.exit(f"op '{row['op']}': unknown shapes_preset '{row['shapes_preset']}'")
    cases = (row.get("perf") or {}).get("cases", [])
    ids = [c.get("id") for c in cases]
    dup = sorted({str(i) for i in ids if ids.count(i) > 1})
    if dup:
        sys.exit(f"op '{row['op']}': perf case ids {dup} are not unique; the runner keys "
                 f"results by id")
    for c in cases:
        group = c.get("group")
        if group is None and "N" not in c:
            sys.exit(f"op '{row['op']}': perf case {c.get('id')} has neither N nor group")
        if group is not None and (
                "N" in c or c.get("M") != 1 or c.get("zp", "none") == "fp16"
                or not isinstance(group, list) or not 2 <= len(group) <= GROUP_MAX_SEGMENTS):
            sys.exit(f"op '{row['op']}': perf case {c.get('id')}: a group is a list of "
                     f"2-{GROUP_MAX_SEGMENTS} widths at M=1, given instead of N, with u8 or "
                     f"no zero points")
    routing = row.get("routing")
    if routing:
        if not cases:
            sys.exit(f"op '{row['op']}': routing needs perf cases to trace")
        for arch, by_case in (routing.get("arches") or {}).items():
            missing = [i for i in ids if i not in by_case]
            unknown = [i for i in by_case if i not in ids]
            if missing or unknown:
                sys.exit(f"op '{row['op']}': routing for {arch} must list every perf case "
                         f"exactly; missing {missing}, unknown {unknown}")
            errors = ep_routing.check_specs(by_case, routing.get("template_params") or {})
            if errors:
                sys.exit(f"op '{row['op']}': routing for {arch}: " + "; ".join(errors))


def _require_dir(path, what):
    if not os.path.isdir(path):
        sys.exit(f"{what} not found: {path}")


def _require_file(path, what):
    if not os.path.isfile(path):
        sys.exit(f"{what} not found: {path}")


def ep_kernels_dir(ep_root):
    return os.path.join(ep_root, "lib", "Runtime", "Kernels")


def resolve_ep_root(ep_repo):
    """Return the hip-ep source root (the dir holding lib/ and test/). Accepts a
    ROCm/hip-ep checkout as-is, or a repo that nests it under hip-ep/ (e.g. the
    hip-ep-2bit-fpzp fork)."""
    _require_dir(ep_repo, "--ep-repo")
    for root in (ep_repo, os.path.join(ep_repo, "hip-ep")):
        if os.path.isdir(ep_kernels_dir(root)):
            return os.path.abspath(root)
    sys.exit(f"--ep-repo {ep_repo} has no lib/Runtime/Kernels (nor hip-ep/lib/Runtime/Kernels)")


def _vendor_ep_kernel(row, ep_repo, out):
    """Copy the editable kernel (the ONLY file GEAK edits) and the ABI headers it
    includes from the EP repo into the task. Returns the kernel's EP-tree path."""
    kdir = ep_kernels_dir(ep_repo)
    kernel = os.path.join(kdir, "hip", row["kernel_hip"])
    inc_dir = os.path.join(kdir, "include")
    _require_file(kernel, "EP kernel source")
    _require_dir(inc_dir, "EP kernel include dir")

    os.makedirs(os.path.join(out, "kernel_src"), exist_ok=True)
    shutil.copy2(kernel, os.path.join(out, "kernel_src", row["kernel_hip"]))
    inc_out = os.path.join(out, "include")
    os.makedirs(inc_out, exist_ok=True)
    for h in os.listdir(inc_dir):
        if h.endswith(".h"):
            shutil.copy2(os.path.join(inc_dir, h), os.path.join(inc_out, h))
    return kernel


def _find_one(hdir, pred, what):
    matches = sorted(f for f in os.listdir(hdir) if pred(f))
    if not matches:
        sys.exit(f"no {what} found in fast harness dir {hdir}")
    return matches[0]


def gen_fast(row, arch, ep_repo, out):
    hdir = os.path.join(ep_kernels_dir(ep_repo), "test", "example", row["fast_harness"])
    _require_dir(hdir, "fast harness dir")
    test_cpp = _find_one(hdir, lambda f: f.startswith("test_") and f.endswith(".cpp"),
                         "test_*.cpp driver")
    gen_data = _find_one(hdir, lambda f: f.startswith("gen_") and "data" in f
                         and f.endswith(".py") and "model" not in f,
                         "gen_*data*.py generator")

    _vendor_ep_kernel(row, ep_repo, out)
    hout = os.path.join(out, "harness")
    os.makedirs(hout, exist_ok=True)
    for f in (test_cpp, gen_data):
        shutil.copy2(os.path.join(hdir, f), os.path.join(hout, f))

    meta = {
        "op": row["op"], "oracle": "fast", "arch": arch,
        "kernel_file": row["kernel_hip"],
        "target_functions": row["entry_points"],
        "frozen_symbols": row["frozen_symbols"],
        "test_cpp": test_cpp, "gen_data_py": gen_data,
        "bits": row.get("bits", []),
        "shapes": SHAPE_PRESETS[row["shapes_preset"]],
    }
    return meta, os.path.join("kernel_src", row["kernel_hip"])


def _git(root, *args):
    r = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, check=False)
    return r.stdout.strip() if r.returncode == 0 else None


def ep_base_sha(ep_root, kernel):
    """HEAD of the EP checkout the kernel is vendored from, or None when ep_root
    is not a git tree. The vendored kernel must equal HEAD's copy: export-patch
    diffs the candidate against this commit."""
    top = _git(ep_root, "rev-parse", "--show-toplevel")
    if not top:
        return None
    rel = os.path.relpath(os.path.realpath(kernel), os.path.realpath(top))
    if _git(top, "status", "--porcelain", "--", rel):
        sys.exit(f"{kernel} has uncommitted changes; commit or stash them so the task's "
                 f"baseline is a commit the exported patch can apply to")
    return _git(top, "rev-parse", "HEAD")


def abi_manifest(row, kernel, inc_dir, kernel_lib):
    """Frozen contract of the vendored kernel: every extern "C" signature, the
    row's frozen_functions/constants, the EP ABI headers it includes, and (when
    the kernel library is already built) its exported C symbols."""
    with open(kernel, encoding="utf-8", errors="replace") as f:
        src = f.read()
    headers = set(os.listdir(inc_dir))
    try:
        man = ep_abi.manifest(src, row.get("frozen_functions", ()),
                              row.get("frozen_constants", ()),
                              [h for h in ep_abi.quoted_includes(src) if h in headers])
    except ValueError as e:
        sys.exit(f"op '{row['op']}': {e}; update {REGISTRY}")
    stale = [s for s in row["frozen_symbols"] if s not in man["extern_c"]]
    if stale:
        sys.exit(f"op '{row['op']}': frozen_symbols {stale} are not extern \"C\" definitions "
                 f"in {row['kernel_hip']}; update {REGISTRY}")
    stale = [e for e in row["entry_points"] if not ep_abi.function_definitions(src, e)]
    if stale:
        sys.exit(f"op '{row['op']}': entry_points {stale} have no definition in "
                 f"{row['kernel_hip']}; update {REGISTRY}")
    if kernel_lib and os.path.isfile(kernel_lib):
        try:
            man["exports"] = ep_abi.exported_c_symbols(kernel_lib)
        except (OSError, RuntimeError) as e:
            sys.exit(f"cannot list the exports of {kernel_lib}: {e}")
    else:
        what = f"--ep-kernel-lib {kernel_lib} is not built yet" if kernel_lib else \
            "no --ep-kernel-lib given"
        print(f"warning: {what}, so compile will not check the rebuilt kernel library's "
              f"exported C symbols; build the EP and pass it to freeze them", file=sys.stderr)
    return man


def find_rocprofv3(ep_env, explicit=None):
    """The rocprofv3 that traces the EP's HIP runtime: --ep-rocprofv3, else the one
    beside a runtime on the EP's LD_LIBRARY_PATH (<root>/lib -> <root>/bin), else
    PATH. One from another ROCm records an empty trace."""
    if explicit:
        return os.path.abspath(explicit)
    for d in (ep_env.get("LD_LIBRARY_PATH") or "").split(os.pathsep):
        if not d or not os.path.isdir(d):
            continue
        cand = os.path.join(os.path.dirname(os.path.abspath(d)), "bin", "rocprofv3")
        if os.access(cand, os.X_OK):
            return cand
    found = shutil.which("rocprofv3")
    return os.path.abspath(found) if found else None


def routing_meta(row, arch, kernel, ep_env, rocprofv3=None):
    """The task's routing config for `arch`, or None when the row has none."""
    routing = row.get("routing")
    if not routing:
        return None
    by_case = (routing.get("arches") or {}).get(arch)
    if by_case is None:
        sys.exit(f"op '{row['op']}' has no routing for {arch}: trace the pristine EP's perf "
                 f"cases under rocprofv3 on {arch} and add them to {REGISTRY}")
    with open(kernel, encoding="utf-8", errors="replace") as f:
        src = f.read()
    stale = sorted({ep_routing.parse_spec(s)[0] for specs in by_case.values() for s in specs
                    if not ep_abi.function_definitions(src, ep_routing.parse_spec(s)[0])})
    if stale:
        sys.exit(f"op '{row['op']}': routing kernels {stale} have no definition in "
                 f"{row['kernel_hip']}; update {REGISTRY}")
    prof = find_rocprofv3(ep_env, rocprofv3)
    if not prof or not os.access(prof, os.X_OK):
        sys.exit(f"op '{row['op']}' checks routing with rocprofv3, and none was found "
                 f"({prof or 'not on LD_LIBRARY_PATH/../bin or PATH'}); pass --ep-rocprofv3 "
                 f"from the ROCm whose HIP runtime the EP loads")
    return {"template_params": routing.get("template_params") or {},
            "cases": {cid: list(specs) for cid, specs in by_case.items()},
            "rocprofv3": prof}


def gen_numeric(row, arch, ep_repo, out, ep_dll, ep_build_cmd, ep_options,
                ep_kernel_lib=None, upstream_ref=DEFAULT_UPSTREAM_REF, ep_env=None, python=None,
                rocprofv3=None):
    kernel_dst = _vendor_ep_kernel(row, ep_repo, out)
    inc_dir = os.path.join(ep_kernels_dir(ep_repo), "include")
    abi = abi_manifest(row, kernel_dst, inc_dir, ep_kernel_lib)
    env = {**row.get("ep_env", {}), **(ep_env or {})}
    routing = routing_meta(row, arch, kernel_dst, env, rocprofv3)
    os.makedirs(os.path.join(out, "scripts"), exist_ok=True)
    shutil.copy2(ABI_SRC, os.path.join(out, "scripts", "ep_abi.py"))
    if routing:
        shutil.copy2(ROUTING_SRC, os.path.join(out, "scripts", "ep_routing.py"))
    if row.get("perf"):
        os.makedirs(os.path.join(out, "harness"), exist_ok=True)
        shutil.copy2(PERF_DRIVER_SRC, os.path.join(out, "harness", "ep_perf_driver.py"))

    meta = {
        "op": row["op"], "oracle": "numeric", "arch": arch,
        "kernel_file": row["kernel_hip"],
        "target_functions": row["entry_points"],
        "frozen_symbols": row["frozen_symbols"],
        "frozen_functions": row.get("frozen_functions", []),
        "frozen_constants": list(abi["constants"]),
        "frozen_variables": list(abi["variables"]),
        "numeric_test": row["numeric_test"],
        "ep_base_sha": ep_base_sha(ep_repo, kernel_dst),
        "abi": abi,
        "numeric": {
            "ep_repo": os.path.abspath(ep_repo),
            "kernel_dst": os.path.abspath(kernel_dst),
            "build_cmd": ep_build_cmd,
            "ep_dll": os.path.abspath(ep_dll),
            "kernel_lib": os.path.abspath(ep_kernel_lib or ep_dll),
            "backend": "ort_ep",
            "ep_name": "AMDGPUExecutionProvider",
            "ep_options": ep_options,
            "ep_env": env,
            "perf": row.get("perf"),
            "routing": routing and {k: routing[k] for k in ("template_params", "cases")},
            "rocprofv3": routing and routing["rocprofv3"],
            "upstream_ref": upstream_ref,
            "python": python,
        },
        "shapes": [],
    }
    return meta, os.path.join("kernel_src", row["kernel_hip"])


def gen_selfcheck(row, arch, out):
    """Self-contained op: copy kernel + frozen harness + ABI header from the
    in-repo template (no EP repo involved)."""
    tdir = os.path.join(TEMPLATES_DIR, row["template"])
    if not os.path.isdir(tdir):
        sys.exit(f"selfcheck template dir not found: {tdir}")
    for sub in ("kernel_src", "harness", "include"):
        src = os.path.join(tdir, sub)
        _require_dir(src, f"selfcheck template {sub}/")
        dst = os.path.join(out, sub)
        os.makedirs(dst, exist_ok=True)
        for f in os.listdir(src):
            shutil.copy2(os.path.join(src, f), os.path.join(dst, f))

    meta = {
        "op": row["op"], "oracle": "selfcheck", "arch": arch,
        "kernel_file": row["kernel_hip"],
        "target_functions": row["entry_points"],
        "frozen_symbols": row["frozen_symbols"],
        "test_cpp": row["test_cpp"],
        "shapes": SHAPE_PRESETS[row["shapes_preset"]],
    }
    return meta, os.path.join("kernel_src", row["kernel_hip"])


def _readme(row, meta, source_rel):
    oracle = meta["oracle"]
    frozen = "\n".join(f"  - `{s}`" for s in row["frozen_symbols"])
    targets = "\n".join(f"  - `{s}`" for s in row["entry_points"])
    if oracle == "selfcheck":
        title = f"# GEAK task: {row['op']} (standalone HIP microbenchmark, {meta['arch']})\n\n"
        intro = (f"Standalone HIP microbenchmark: GEAK edits ONLY `{source_rel}`, which is "
                 f"built with a frozen harness that checks it against an in-harness CPU "
                 f"reference. No ONNX Runtime or EP is involved, so a PASS here does NOT "
                 f"validate EP integration.\n\n")
        caller = "the frozen harness"
    else:
        title = f"# GEAK task: {row['op']} ({oracle} oracle, {meta['arch']})\n\n"
        intro = f"Optimizes the HIP EP `{row['op']}` kernel. GEAK edits ONLY `{source_rel}`.\n\n"
        caller = "the generated EP code"
    notes, gates, export = "", "", ""
    fns = (meta.get("frozen_functions", []) + meta.get("frozen_constants", [])
           + meta.get("frozen_variables", []))
    if oracle == "numeric":
        perf = meta["numeric"].get("perf")
        if perf:
            cases = "\n".join(
                f"  - `{c['id']}`: M={c['M']} K={c['K']} "
                + (f"N={'+'.join(map(str, c['group']))} (one grouped op)" if "group" in c
                   else f"N={c['N']}")
                + f" block_size={c.get('block_size', 128)} zp={c.get('zp', 'none')}"
                for c in perf["cases"])
            perf_note = (
                "- `performance` reports, per case below, the median per-op GPU time from "
                "the EP's own trace (`HIPDNN_EP_TRACE_FILE`), measured by the frozen "
                "`harness/ep_perf_driver.py` on a graph of independent ops with distinct "
                "weights (so weights stream from DRAM as in a real model). The first op of "
                "each inference and the warmup inferences are dropped. An op's time runs "
                "from the end of the previous op, so it includes the GPU's dispatch gap "
                "before each of its kernels: a launch removed counts as well as a faster "
                "kernel, unless that launch is written in a frozen definition. Every case "
                "is also checked against ORT's CPU EP, in `correctness` "
                "too.\n" + cases + "\n")
        else:
            perf_note = ("- `performance` reports pytest `--durations` wall time per test "
                         "(ORT session setup + graph execution), NOT kernel latency. Treat "
                         "it as a coarse signal.\n")
        routing = meta["numeric"].get("routing")
        if routing:
            perf_note += (
                "- `correctness` also runs each perf case under `rocprofv3` (one process "
                "per case) and fails if the case no longer launches each kernel below at "
                "least once per op, or launches a kernel that another case lists or that "
                "the editable file does not define. Adding, splitting or fusing kernels "
                "within a case's path is fine; template arguments not shown here (tile "
                "sizes, block size) are free.\n"
                + "".join(f"  - `{cid}`: " + ", ".join(f"`{s}`" for s in specs) + "\n"
                          for cid, specs in routing["cases"].items()))
        env = ", ".join(f"`{k}={v}`" for k, v in meta["numeric"].get("ep_env", {}).items())
        notes = (
            "## Notes\n"
            "- `compile` first rejects a candidate that changes any frozen item above "
            "(comments and whitespace are ignored), then overlays it onto the EP tree, "
            "runs the configured EP build, checks the kernel library was rebuilt"
            + (" and exports the same C symbols as the baseline" if meta["abi"].get("exports")
               is not None else "") +
            ", copies the shared libraries next to the EP library plus the rebuilt kernel "
            "library into `build/ep/` with a manifest of the kernel source they came from, "
            "and restores the EP tree's original kernel. Correctness/performance load only "
            "that snapshot, and refuse it if `kernel_src/` changed since.\n"
            "- EP runs drop every inherited `HIPDNN_*` variable"
            + (f" and set {env}" if env else "") + ".\n"
            + (f"- pytest and the perf driver run under `{meta['numeric']['python']}`, "
               "whatever `python3` runs `task_runner.py`.\n"
               if meta["numeric"].get("python") else "")
            + perf_note + "\n")
        gates = ("Every `extern \"C\"` signature in the kernel file is frozen, and so are "
                 "these whole definitions (dispatch gates, the helpers they call, and the "
                 "namespace-scope constants, config tables and state they read): they "
                 "decide which kernel a shape reaches. A launch written in one of these "
                 "bodies stays as it is; the launchers, autotuning and kernels they call "
                 "are editable unless listed. State only these functions touch may not be "
                 "used anywhere else, no `#define`/`#undef` may be added or changed for a "
                 "name they use, and no call that sets an environment variable may be "
                 "added.\n"
                 + "".join(f"  - `{s}`\n" for s in fns) + "\n") if fns else ""
        export = ("\n`export-patch` writes `build/hip_ep.patch`, the candidate as a diff "
                  f"against EP commit `{meta['ep_base_sha']}`, and checks it applies there "
                  f"and to `{meta['numeric']['upstream_ref']}`:\n"
                  "```\npython3 scripts/task_runner.py export-patch\n```\n"
                  if meta.get("ep_base_sha") else "")
    return (
        title + intro +
        f"## Optimization targets (editable)\n{targets}\n\n"
        f"## FROZEN contract\n"
        f"These signatures (declared in `include/`) are what {caller} calls; they must "
        f"NOT change. Their implementations in `kernel_src/` remain editable"
        + (", except the definitions frozen whole below" if gates else "") + ".\n"
        f"{frozen}\n\n"
        + gates + notes +
        "## Run\n```\npython3 scripts/task_runner.py compile\n"
        "python3 scripts/task_runner.py correctness\n"
        "python3 scripts/task_runner.py performance\n```\n" + export
    )


def write_task(out, row, meta, source_rel):
    os.makedirs(os.path.join(out, "scripts"), exist_ok=True)
    shutil.copy2(RUNNER_SRC, os.path.join(out, "scripts", "task_runner.py"))
    with open(os.path.join(out, "task_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    config = {
        "source_file_path": [source_rel],
        "target_kernel_functions": row["entry_points"],
        "compile_command": ["python3 scripts/task_runner.py compile"],
        "correctness_command": ["python3 scripts/task_runner.py correctness"],
        "performance_command": ["python3 scripts/task_runner.py performance"],
        "task_type": "hip_ep2hip_ep",
        "prompt": {"source_code": None, "instructions": None, "cheatsheet": None},
    }
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(config, f, sort_keys=False, default_flow_style=False)

    with open(os.path.join(out, "README.md"), "w") as f:
        f.write(_readme(row, meta, source_rel))


def main():
    ap = argparse.ArgumentParser(description="Generate a GEAK EP-kernel task dir")
    ap.add_argument("--op", required=True)
    ap.add_argument("--arch", default="gfx1151")
    ap.add_argument("--ep-repo", help="hip-ep source root (a ROCm/hip-ep checkout, or a "
                    "repo nesting it under hip-ep/); required for fast/numeric oracles, "
                    "unused for selfcheck")
    ap.add_argument("--out", required=True, help="task dir to create")
    ap.add_argument("--ep-dll", help="(numeric) EP shared lib registered with ORT; the "
                    "shared libs in its directory are snapshotted alongside it")
    ap.add_argument("--ep-build-cmd", help="(numeric) shell command, run in the hip-ep "
                    "source root, "
                    "that rebuilds the EP from the EP tree")
    ap.add_argument("--ep-kernel-lib", help="(numeric) link output of the library holding "
                    "the compiled kernel, which the EP loads from its own directory (HIP "
                    "EP: <build>/lib/Runtime/Kernels/libcustom_kernels_<arch>.so). Use the "
                    "link output, not a post-build copy: copies are skipped when the bytes "
                    "are unchanged. Defaults to --ep-dll")
    ap.add_argument("--ep-option", action="append", default=[],
                    help="(numeric) repeatable KEY=VALUE for the EP")
    ap.add_argument("--ep-upstream-ref", default=DEFAULT_UPSTREAM_REF,
                    help="(numeric) ref in the EP checkout that export-patch also checks "
                    "the patch against (besides the commit the task was generated from)")
    ap.add_argument("--ep-env", action="append", default=[], metavar="KEY=VALUE",
                    help="(numeric) repeatable; env var set for every EP run, on top of the "
                    "registry's ep_env (e.g. LD_LIBRARY_PATH=<the HIP runtime the EP was "
                    "built against>)")
    ap.add_argument("--ep-python", default=None,
                    help="(numeric) interpreter with the EP test suite's requirements (pytest, "
                    "onnxruntime, onnx, numpy); pytest and the perf driver run under it instead "
                    "of the one running task_runner.py")
    ap.add_argument("--ep-rocprofv3", default=None,
                    help="(numeric, ops with routing) rocprofv3 from the ROCm whose HIP runtime "
                    "the EP loads. Defaults to <dir>/../bin/rocprofv3 for a dir on the EP's "
                    "LD_LIBRARY_PATH, then to PATH")
    args = ap.parse_args()
    if args.ep_python and not os.access(args.ep_python, os.X_OK):
        sys.exit(f"--ep-python {args.ep_python}: not an executable")
    ep_env = {}
    for entry in args.ep_env:
        key, sep, value = entry.partition("=")
        if not sep or not key:
            sys.exit(f"--ep-env {entry!r}: expected KEY=VALUE")
        ep_env[key] = value

    row = find_op(load_registry(), args.op)
    validate_row(row)
    oracle = row["oracle"]
    if args.arch not in row["arches"]:
        sys.exit(f"--arch {args.arch} is not supported by '{args.op}'; "
                 f"registry arches: {row['arches']}")
    if oracle != "selfcheck":
        if not args.ep_repo:
            sys.exit(f"--ep-repo is required for the {oracle} oracle")
        args.ep_repo = resolve_ep_root(args.ep_repo)
    if oracle == "numeric":
        if not args.ep_build_cmd:
            sys.exit("--ep-build-cmd is required for the numeric oracle: without it the "
                     "candidate in kernel_src/ is never compiled into the EP")
        if not args.ep_dll:
            sys.exit("--ep-dll is required for the numeric oracle (the library "
                     "--ep-build-cmd produces)")

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    if oracle == "selfcheck":
        meta, source_rel = gen_selfcheck(row, args.arch, out)
    elif oracle == "fast":
        meta, source_rel = gen_fast(row, args.arch, args.ep_repo, out)
    else:
        meta, source_rel = gen_numeric(row, args.arch, args.ep_repo, out,
                                       args.ep_dll, args.ep_build_cmd, args.ep_option,
                                       args.ep_kernel_lib, args.ep_upstream_ref, ep_env,
                                       args.ep_python and os.path.abspath(args.ep_python),
                                       args.ep_rocprofv3)
    write_task(out, row, meta, source_rel)
    print(f"Generated {oracle} task for '{args.op}' at {out}")
    print(f"  source_file_path: {source_rel}")
    print(f"  targets: {', '.join(row['entry_points'])}")


if __name__ == "__main__":
    main()
