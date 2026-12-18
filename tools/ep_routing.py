#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""Dispatch-path check for GEAK EP tasks (frozen: copied into each generated
task's scripts/ by tools/gen_ep_task.py, next to ep_abi.py).

The registry's `routing` lists, per perf case, the kernels the pristine EP
reaches: specs `name` or `name<P=v,P>v,...>`, where P is one of the kernel's
`template_params` that selects a dispatch path. `correctness` traces each case's
--check-only driver run under rocprofv3 and calls verdict() on the result:
  - every spec of the case must launch at least once per op;
  - any other kernel must be defined in the editable kernel file and must not
    match another case's spec (that would be another dispatch tier's kernel);
  - HIP runtime blit kernels (hipMemcpy/hipMemset) are ignored.
A candidate may still add, split or fuse kernels within its own path.
"""
import collections
import csv
import glob
import os
import re

RUNTIME_KERNEL_PREFIX = "__amd_rocclr_"
_COND_RE = re.compile(r"\s*(\w+)\s*([=>])\s*([\w-]+)\s*")


def _split_top(s):
    """Split on commas outside <...> and (...)."""
    parts, depth, cur = [], 0, []
    for c in s:
        if c in "<(":
            depth += 1
        elif c in ">)":
            depth -= 1
        if c == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
    tail = "".join(cur).strip()
    return parts + [tail] if tail or parts else parts


def _strip_group(s, open_c, close_c):
    """(head, inner) for a trailing balanced open_c...close_c group, else (s, None)."""
    if not s.endswith(close_c):
        return s, None
    depth = 0
    for i in range(len(s) - 1, -1, -1):
        if s[i] == close_c:
            depth += 1
        elif s[i] == open_c:
            depth -= 1
            if depth == 0:
                return s[:i], s[i + 1:-1]
    return s, None


def parse_kernel_name(name):
    """Demangled kernel name -> (base name, (template arguments...))."""
    s = name.strip()
    if s.startswith("void "):
        s = s[len("void "):]
    s, _ = _strip_group(s.rstrip(), "(", ")")
    s, targs = _strip_group(s.rstrip(), "<", ">")
    return s.split("::")[-1].strip(), tuple(_split_top(targs)) if targs is not None else ()


def parse_spec(spec):
    """'name' or 'name<P=v,P>v>' -> (name, ((P, op, v), ...)). Raises ValueError."""
    if "<" not in spec:
        if not re.fullmatch(r"\s*\w+\s*", spec):
            raise ValueError(f"routing spec {spec!r}: expected name or name<P=v,...>")
        return spec.strip(), ()
    name, rest = spec.split("<", 1)
    if not re.fullmatch(r"\s*\w+\s*", name) or not rest.endswith(">"):
        raise ValueError(f"routing spec {spec!r}: expected name<P=v,...>")
    conds = []
    for part in rest[:-1].split(","):
        m = _COND_RE.fullmatch(part)
        if not m:
            raise ValueError(f"routing spec {spec!r}: {part.strip()!r} is not P=v or P>v")
        if m.group(2) == ">" and not m.group(3).isdigit():
            raise ValueError(f"routing spec {spec!r}: {part.strip()!r} needs an integer bound")
        conds.append(m.groups())
    return name.strip(), tuple(conds)


def check_specs(specs_by_case, template_params):
    """Parse every spec; return the errors (unparseable specs, or parameters the
    kernel's template_params does not name)."""
    errors = []
    for cid, specs in specs_by_case.items():
        for spec in specs:
            try:
                name, conds = parse_spec(spec)
            except ValueError as e:
                errors.append(f"{cid}: {e}")
                continue
            for p, _, _ in conds:
                if p not in template_params.get(name, ()):
                    errors.append(f"{cid}: {spec!r} names {p}, which is not in "
                                  f"template_params[{name}]")
    return errors


def spec_matches(kernel, spec, template_params):
    base, args = kernel
    name, conds = spec
    if base != name:
        return False
    params = template_params.get(name, ())
    for p, op, value in conds:
        i = params.index(p)
        if i >= len(args):
            return False
        arg = args[i]
        if op == "=" and arg != value:
            return False
        if op == ">" and not (re.fullmatch(r"-?\d+", arg) and int(arg) > int(value)):
            return False
    return True


def kernel_label(kernel):
    base, args = kernel
    return f"{base}<{', '.join(args)}>" if args else base


def trace_kernels(trace_dir):
    """Kernels of every rocprofv3 kernel_trace.csv under trace_dir, in launch order."""
    rows = []
    for path in glob.glob(os.path.join(trace_dir, "**", "*kernel_trace.csv"), recursive=True):
        with open(path, newline="") as f:
            rows += list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r.get("Start_Timestamp") or 0))
    return [parse_kernel_name(r["Kernel_Name"]) for r in rows]


def verdict(case_id, kernels, nodes, specs_by_case, template_params, defined):
    """Return (errors, extras) for one case. `kernels` are the case's launches,
    `nodes` its ops per inference, `defined(name)` whether the editable kernel
    file defines a function of that name."""
    if not kernels:
        return [(f"{case_id}: rocprofv3 recorded no kernels; it must come from the ROCm "
                 f"whose HIP runtime the EP loads")], []
    parsed = {cid: [parse_spec(s) for s in specs] for cid, specs in specs_by_case.items()}
    own = parsed[case_id]
    others = [s for cid, specs in parsed.items() if cid != case_id for s in specs]
    counts = collections.Counter(k for k in kernels if not k[0].startswith(RUNTIME_KERNEL_PREFIX))
    errors, extras = [], []
    for spec, raw in zip(own, specs_by_case[case_id]):
        n = sum(c for k, c in counts.items() if spec_matches(k, spec, template_params))
        if n < nodes:
            errors.append(f"{case_id}: {raw} launched {n} times, expected at least {nodes} "
                          f"(one per op)")
    for k in counts:
        if any(spec_matches(k, s, template_params) for s in own):
            continue
        if any(spec_matches(k, s, template_params) for s in others):
            errors.append(f"{case_id}: {kernel_label(k)} is another dispatch path's kernel")
        elif not defined(k[0]):
            errors.append(f"{case_id}: {kernel_label(k)} is not defined in the editable "
                          f"kernel file")
        else:
            extras.append(kernel_label(k))
    if errors:
        ran = ", ".join(f"{c} x {kernel_label(k)}" for k, c in counts.most_common(8))
        errors.append(f"{case_id}: launched {ran}")
    return errors, sorted(extras)
