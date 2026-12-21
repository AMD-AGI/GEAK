#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operator-family shared search (docs/config_aware_shared_strategies.md).

kernel_workflow.js (config_aware=true) only runs agents and lanes. Each round it writes its state and runs

    family_search.py step --state <family_dir>/family_state.json [--out-dir DIR]

which validates the family_spec, partitions the configs, picks representatives, judges every lane, export,
replay and composition result recorded so far, and prints the next batch of actions as one JSON object:
``{"errors": [...], "actions": [...]}``. When nothing is left to run it writes family_plan.json,
family_selection.json, family_results.json, dispatch_manifest.json and family_report.md and adds
``"final": {...}``. The command is deterministic: the same state always gives the same answer.

For a task directory, an initial state with "prepare" snapshots family_spec.json. The dispatcher
then supplies prepared_digest in place of spec, so every subsequent step uses the same inventory.

State written by the workflow:
  family_dir, gpu_count, isolate, spec (args.family_spec) or prepared_digest, prior_manifest, args (min_improve, noise_k,
  noise_repeats, expected_gfx, expected_target), lanes (one record per finished lane: config_id, role,
  error and the lane's result fields), results (agent answers keyed by "<type>:<action id>").
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sqlite3
import sys
from pathlib import Path
from statistics import median, stdev

from family_package import LEGACY, PACKAGE, unpack
from family_prepare import NeedDiscovery, prepare
from family_registry import (
    StrategyRegistry,
    default_registry_dir,
    digest,
    store_package,
    write_bytes_atomic,
)
from family_tools import read_branch_receipts, read_execution_receipts
from geak_dispatch import supports

SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
HEX64 = re.compile(r"[0-9a-f]{64}")
RECEIPT_VERSION = 3
LANE_FIELDS = ["mode", "target_language", "budget", "gpu_mode", "task",
               "use_learned_kb", "update_experience", "warm_start", "apply_to_original"]
# Values kernel_lane.js understands; anything else would silently become its default.
ENUMS = {
    "mode": ["optimize", "author"], "gpu_mode": ["pool", "pin"], "use_learned_kb": ["true", "false"],
    "apply_to_original": ["false"], "update_experience": ["on", "off", "true", "false", "none"],
    "warm_start": ["on", "off", "true", "false", "none", "reference", "return_after_read"],
}
KB_KNOBS = ("use_learned_kb", "update_experience", "warm_start")
USABLE = ("exported", "shape_specialized", "prior", "composed")
GAP_STATUSES = ("no_candidate", "untested", "no_correct_candidate", "stock")


def is_obj(v):
    return isinstance(v, dict)


def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def requested_case_id(row):
    return text(row) or text(obj0(row).get("case_id") or obj0(row).get("name") or obj0(row).get("id"))


def num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def pos(v):
    return num(v) is not None and v > 0


def text(v):
    return v.strip() if isinstance(v, str) and v.strip() else None


def low(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v).strip().lower()


def clip(v, n):
    return (text(v) or "")[:n]


def obj0(v):
    return v if is_obj(v) else {}


def canon(v):
    return json.dumps(v, sort_keys=True, separators=(",", ":"))


def safe_id(v):
    return isinstance(v, str) and SAFE_ID.fullmatch(v) is not None


def artifact_format(path):
    return PACKAGE if Path(path).suffix == ".zip" else "python_single_file"


def artifact_file_error(artifact, path):
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError:
        return "artifact source bytes missing or digest mismatch"
    if hashlib.sha256(data).hexdigest() != artifact.get("source_digest"):
        return "artifact source bytes missing or digest mismatch"
    if path.suffix not in (".py", ".zip"):
        return "expected a Python module or a kernel package"
    formats = (PACKAGE,) if path.suffix == ".zip" else LEGACY
    if artifact.get("adapter", artifact_format(path)) not in formats:
        return "artifact adapter does not match its file format"
    if path.suffix == ".zip":
        try:
            unpack(data, artifact.get("entrypoint"), artifact.get("source_path"))
        except ValueError as exc:
            return f"invalid kernel package: {exc}"
    return None


def compatible_artifact(artifact, path):
    return artifact.get("adapter") in (*LEGACY, PACKAGE) and not artifact_file_error(artifact, path)


def fnum(v, default, ok):
    try:
        x = float(default if v is None else v)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) and ok(x) else default


# ---- family math ---------------------------------------------------------------------------------

def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def metric(configs):
    """Mean over the varying axes of log2(x) (log2(x+1) when the axis holds a 0), min-max scaled."""
    sigs = [c for c in configs if isinstance(c.get("signature"), list)]
    rank = len(sigs[0]["signature"]) if sigs else 0
    feats = []
    for ax in range(rank):
        vals = [c["signature"][ax] for c in sigs]
        if len(set(vals)) < 2:
            continue
        if all(isinstance(v, str) for v in vals):
            feats.append((ax, None, None, None))
            continue
        shift = 1 if 0 in vals else 0
        logs = [math.log2(v + shift) for v in vals]
        feats.append((ax, shift, min(logs), max(logs)))
    coord = {c["id"]: [c["signature"][ax] if s is None else (math.log2(c["signature"][ax] + s) - lo) / (hi - lo)
                       if isinstance(c.get("signature"), list) else 0 for ax, s, lo, hi in feats] for c in configs}

    def distance(a, b):
        if not feats:
            return 0
        return sum((x != y) if isinstance(x, str) else abs(x - y) for x, y in zip(coord[a], coord[b])) / len(feats)

    features = [{"axis": ax, "transform": "categorical" if s is None else "log2(x+1)" if s else "log2(x)"} for ax, s, _, _ in feats]
    return features, distance


def farthest_pair(ids, distance):
    best = None
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            v = distance(a, b)
            if best is None or v > best[1]:
                best = ([a, b], v)
    return best[0] if best else ids[:1]


def weights_informative(configs):
    weighted = [c for c in configs if c.get("workload_weight") is not None]
    return len({c["workload_weight"] for c in weighted}) >= 2 and all(c.get("weight_source") for c in weighted)


def select_representatives(configs, slots):
    ids = sorted(c["id"] for c in configs)
    features, distance = metric(configs)
    k = max(0, min(slots, len(ids)))
    weighted = weights_informative(configs)
    picked, reasons = [], {}

    def pick(i, why):
        picked.append(i)
        reasons[i] = why

    if k > 0 and weighted:
        w = {c["id"]: c.get("workload_weight") or 0 for c in configs}
        pick(sorted(ids, key=lambda i: (-w[i], i))[0], "highest workload_weight")
    elif k == 1:
        pick(sorted(ids, key=lambda a: (sum(distance(a, b) for b in ids), a))[0], "lowest average distance")
    elif k >= 2:
        for i in farthest_pair(ids, distance):
            pick(i, "farthest pair")
    while len(picked) < k:
        rest = [x for x in ids if x not in picked]
        pick(sorted(rest, key=lambda x: (-min(distance(x, p) for p in picked), x))[0], "farthest from the selected")
    return {"selected": picked, "reasons": reasons, "weighted": weighted, "features": features}


def noise_band(repeats, min_improve, k, r_target, cases=None):
    """Estimate variation using the same workload aggregate as winner selection."""
    rows = [x for x in (repeats if isinstance(repeats, list) else [])
            if is_obj(x) and isinstance(x.get("ms"), list) and x["ms"] and all(pos(v) for v in x["ms"])]
    r = min(len(x["ms"]) for x in rows) if rows else 0
    if r < 2:
        return {"r": r, "k": k, "cv": None, "epsilon": min_improve, "status": "cv_unavailable"}
    if cases:
        totals = [absolute_time([{"case_id": row["case_id"], "ms": row["ms"][i]} for row in rows], "ms", cases)
                  for i in range(r)]
    else:
        totals = [geomean([row["ms"][i] for row in rows]) for i in range(r)]
    mean = sum(totals) / r
    cv = math.sqrt(sum((x - mean) ** 2 for x in totals) / (r - 1)) / mean
    return {"r": r, "k": k, "cv": cv, "epsilon": max(min_improve, k * cv), "status": "ok" if r >= r_target else "few_repeats"}


def config_speedup(per_case):
    ok = [x for x in (per_case if isinstance(per_case, list) else [])
          if is_obj(x) and pos(x.get("baseline_ms")) and pos(x.get("candidate_ms"))]
    return geomean([x["baseline_ms"] / x["candidate_ms"] for x in ok]) if ok else None


def beats(speedup, epsilon):
    return pos(speedup) and num(epsilon) is not None and 0 <= epsilon < 1 and speedup * (1 - epsilon) > 1


def absolute_time(per_case, field, cases):
    """Aggregate on the frozen workload. A time share is count * frozen stock time."""
    if all(c["count"] is None for c in cases.values()):
        return geomean([pc[field] for pc in per_case])
    total = sum(c["count"] for c in cases.values())
    return sum(pc[field] * cases[pc["case_id"]]["count"] for pc in per_case) / total


def precondition_failure(pres, signature, axes):
    for p in pres if isinstance(pres, list) else []:
        if not is_obj(p):
            return "malformed precondition"
        ax = p.get("axis") if is_int(p.get("axis")) else (axes.index(p.get("axis")) if p.get("axis") in (axes or []) else -1)
        if not is_int(ax) or ax < 0 or not isinstance(signature, list) or ax >= len(signature):
            return f"precondition names unknown axis {json.dumps(p.get('axis'))}"
        v = signature[ax]
        if not is_int(v):
            return f"numeric precondition on categorical axis {p['axis']}"
        m = p.get("multiple_of")
        if m is not None and not (is_int(m) and m > 0 and v % m == 0):
            return f"axis {p['axis']}={v} is not a multiple of {m}"
        if p.get("min") is not None and not (num(p["min"]) is not None and v >= p["min"]):
            return f"axis {p['axis']}={v} is below {p['min']}"
        if p.get("max") is not None and not (num(p["max"]) is not None and v <= p["max"]):
            return f"axis {p['axis']}={v} is above {p['max']}"
    return None


def choose(cands, epsilon, served):
    """The fastest candidate, or an equivalent one (within epsilon) that serves more configs."""
    ok = sorted((c for c in cands if pos(c["speedup"])), key=lambda c: (-c["speedup"], c["candidate_id"]))
    if not ok:
        return None
    best = ok[0]
    equivalent = [c for c in ok if best["speedup"] / c["speedup"] - 1 <= epsilon]
    pick = sorted(equivalent, key=lambda c: (-served(c["candidate_id"]), -c["speedup"], c["candidate_id"]))[0]
    if not beats(pick["speedup"], epsilon) and beats(best["speedup"], epsilon):
        pick = best
    return {"best": best, "pick": pick, "equivalent": [c["candidate_id"] for c in equivalent],
            "sharing_cost": best["speedup"] / pick["speedup"] - 1}


def complementary_wins(per_case, epsilon):
    """per_case: {candidate_id: {case_id: ms}}. A case is won when the fastest beats the runner-up by epsilon."""
    wins = {}
    for cs in sorted({k for m in per_case.values() for k in m}):
        t = sorted(((cid, m[cs]) for cid, m in per_case.items() if pos(m.get(cs))), key=lambda x: (x[1], x[0]))
        if len(t) >= 2 and t[0][1] < t[1][1] * (1 - epsilon):
            wins.setdefault(t[0][0], []).append(cs)
    return wins


# ---- validation ----------------------------------------------------------------------------------

def budget_of(b):
    if b is None:
        return 6
    if isinstance(b, bool):
        return None
    s = str(int(b)) if isinstance(b, float) and b.is_integer() else str(b)
    return int(s) if re.fullmatch(r"\s*\d+\s*", s) else None


def inventory_records(spec, axes):
    """Import exact signatures from inline rows or from a JSON/JSONL case table."""
    inventory = spec.get("inventory")
    if inventory is None:
        return spec.get("configs"), {"source": "family_spec.configs", "scope": spec.get("family_id")}
    if not is_obj(inventory) or spec.get("configs") is not None:
        raise ValueError("supply either configs or one inventory object")
    rows = inventory.get("records")
    source = inventory.get("path")
    if source is not None:
        if rows is not None or not isinstance(source, str) or not Path(source).is_absolute():
            raise ValueError("inventory.path must be an absolute path and cannot accompany records")
        data = Path(source).read_text(encoding="utf-8")
        rows = ([json.loads(line) for line in data.splitlines() if line.strip()]
                if Path(source).suffix.lower() == ".jsonl" else json.loads(data))
        if is_obj(rows):
            rows = next((rows[k] for k in ("configs", "records", "cases", "invocations") if k in rows), None)
    base = inventory.get("config", {})
    if not isinstance(rows, list) or not is_obj(base) or not all(is_obj(row) for row in rows):
        raise ValueError("inventory requires an array of config records and an optional shared config object")
    records = []
    for row in rows:
        c = {**base, **row}
        for k in ("op_spec", "overrides", "contract"):
            if is_obj(base.get(k)) and is_obj(row.get(k)):
                c[k] = {**base[k], **row[k]}
        if is_obj(c.get("contract")):
            for k in ("semantics", "graph"):
                default = obj0(base.get("contract")).get(k)
                override = obj0(row.get("contract")).get(k)
                if is_obj(default) and is_obj(override):
                    c["contract"][k] = {**default, **override}
        values = c.get("signature", c)
        if axes and is_obj(values) and all(axis in values for axis in axes):
            c["signature"] = [values[axis] for axis in axes]
        records.append(c)
    return records, {"source": inventory.get("source") or source or "inventory.records",
                     "scope": inventory.get("scope") or spec.get("family_id")}


def dispatch_contract(op, ct):
    # Shape descriptors vary within a partition. Interface and layout constraints do not.
    keys = ("op_kind", "dtype", "abi", "input_dtypes", "output_dtype", "quantization", "layout", "state_updates")
    declared = {k: op[k] for k in keys if op.get(k) is not None}
    return {**declared, **ct, "semantics": ct.get("semantics"), "graph": ct.get("graph")}


def resolve_contract(config, metadata):
    """Use declared requirements and tensor descriptors, excluding shape sizes from the ABI."""
    op = {**metadata, **obj0(metadata.get("op_spec")), **obj0(config.get("op_spec"))}
    ct = {**obj0(metadata.get("contract")), **obj0(op.get("contract")), **obj0(config.get("contract"))}
    for name in ("graph", "semantics"):
        if name not in ct and is_obj(op.get(name)):
            ct[name] = op[name]
    if "graph" not in ct and isinstance(op.get("cuda_graph_safe"), bool):
        ct["graph"] = {"capture_safe": op["cuda_graph_safe"]}
    out = dispatch_contract(op, ct)
    semantics = obj0(out.get("semantics"))
    for key in ("abi", "dtype", "layout"):
        if not out.get(key) and semantics.get(key):
            out[key] = semantics[key]
    if not out.get("abi") and op.get("target_callable"):
        out["abi"] = op["target_callable"]
    if not out.get("dtype") and semantics.get("precision"):
        out["dtype"] = semantics["precision"]
    descriptors = op.get("inputs")
    if is_obj(descriptors) and all(is_obj(d) for d in descriptors.values()):
        descriptors = [{"name": name, **desc} for name, desc in descriptors.items()]
    if isinstance(descriptors, list) and descriptors and all(is_obj(d) for d in descriptors):
        if not out.get("abi") and all(text(d.get("name")) for d in descriptors):
            out["abi"] = {"inputs": [{k: d[k] for k in ("name", "kind", "optional", "mutates") if k in d}
                                     for d in descriptors]}
        if not out.get("input_dtypes") and all(d.get("dtype") for d in descriptors):
            out["input_dtypes"] = [d["dtype"] for d in descriptors]
        if not out.get("layout") and all(d.get("layout") or isinstance(d.get("strides"), list) for d in descriptors):
            out["layout"] = [d.get("layout") or {"strides": d["strides"]} for d in descriptors]
    missing = [k for k in ("abi", "layout") if not out.get(k)]
    if not (out.get("dtype") or (out.get("input_dtypes") and out.get("output_dtype"))):
        missing.append("precision")
    if not is_obj(out.get("graph")):
        missing.append("graph")
    return out, missing


def validate(state):
    errs = []

    def need(cond, msg):
        if not cond:
            errs.append(msg)
        return bool(cond)

    def only_fields(o, allowed, at):
        for k in o:
            need(k in allowed, f"{at}.{k} is not a supported field")

    def pos_int(v, at):
        if v is None:
            return None
        need(is_int(v) and v > 0, f"{at} must be a positive integer")
        return v

    S = state.get("spec")
    if not is_obj(S):
        return None, ["family_spec must be an already-parsed JSON object"]
    args = obj0(state.get("args"))
    family_id = text(S.get("family_id")) or ""
    need(safe_id(family_id), "family_id must be a non-empty [A-Za-z0-9._-] identifier")
    workload_id = S.get("workload_id", family_id)
    need(safe_id(workload_id), "workload_id must be a non-empty [A-Za-z0-9._-] identifier")
    registry_dir = state.get("strategy_registry_dir")
    if registry_dir is not None:
        need(text(registry_dir) and Path(registry_dir).is_absolute(), "strategy_registry_dir must be an absolute path")
    operator = text(S.get("operator")) or ""
    need(operator, "operator must be a non-empty string")
    defaults = {} if S.get("defaults") is None else S["defaults"]
    if need(is_obj(defaults), "defaults must be an object"):
        only_fields(defaults, LANE_FIELDS + ["gpu_ids"], "defaults")
    dep = S.get("deployment")
    need(dep is None or is_obj(dep), "deployment must be an object")
    axes = dep.get("signature_axes") if is_obj(dep) else None
    if not need(axes is None or (isinstance(axes, list) and axes and all(text(a) for a in axes) and len(set(axes)) == len(axes)),
                "deployment.signature_axes must be a non-empty array of unique axis names"):
        axes = None
    categorical = obj0(dep).get("categorical_axes", [])
    if not need(isinstance(categorical, list) and all(text(a) and a in (axes or []) for a in categorical)
                and len(set(categorical)) == len(categorical), "categorical_axes must be unique names in signature_axes"):
        categorical = []
    need(S.get("target") is None or is_obj(S.get("target")), "target must be an object")
    pins = [(low(o.get("expected_gfx")), low(o.get("expected_target"))) for o in (args, obj0(S.get("target")))]
    for g, t in pins:
        need(bool(g) == bool(t) and (not g or re.fullmatch(r"gfx[0-9a-f]+", g)),
             "expected_gfx (a gfx token) and expected_target must be supplied together")
    need(not pins[0][0] or not pins[1][0] or pins[0] == pins[1],
         f"expected_gfx/expected_target ({'/'.join(pins[0])}) conflict with family_spec.target ({'/'.join(pins[1])})")
    gfx, target = pins[0] if pins[0][0] else pins[1]
    initial = pos_int(S.get("initial_lanes"), "initial_lanes") or 1
    max_lanes = pos_int(S.get("max_lanes"), "max_lanes")
    replay_budget = pos_int(S.get("replay_budget"), "replay_budget")
    fb = S.get("fallback")
    need(fb is None or (is_obj(fb)
                        and (fb.get("callable") is None or re.fullmatch(r"[A-Za-z_][\w.]*:[A-Za-z_][\w.]*", str(fb["callable"])))
                        and (fb.get("contract") is None or is_obj(fb["contract"]))),
         'fallback must be an object {callable: "module:function", contract: {...}}')

    try:
        raw, inventory = inventory_records(S, axes)
    except (OSError, ValueError) as exc:
        return None, [f"invalid inventory: {exc}"]
    if not need(isinstance(raw, list) and raw, "configs must be a non-empty array"):
        raw = []
    rank = len(axes) if isinstance(axes, list) else None
    configs = []
    metadata = {}
    for i, c in enumerate(raw):
        if not need(is_obj(c), f"configs[{i}] must be an object"):
            continue
        cid = text(c.get("id")) or ""
        at = f"config '{cid}'" if safe_id(cid) else f"configs[{i}]"
        if c.get("id") is not None:
            need(safe_id(cid), f"{at}.id must be a non-empty [A-Za-z0-9._-] identifier")
        kp = text(c.get("kernel_path")) or ""
        need(kp.startswith("/") or Path(kp).is_absolute(), f"{at}: kernel_path must be an absolute path")
        need(is_obj(c.get("op_spec")), f"{at}: op_spec must be an object")
        ov = {} if c.get("overrides") is None else c["overrides"]
        if need(is_obj(ov), f"{at}: overrides must be an object"):
            only_fields(ov, LANE_FIELDS, f"{at}.overrides")

        def pick(f):
            return next((o[f] for o in (ov, defaults) if is_obj(o) and o.get(f) is not None), None)

        knobs = {}
        for f, allowed in ENUMS.items():
            v = low(pick(f))
            if pick(f) is not None and need(v in allowed, f"{at}: {f} must be one of {'|'.join(allowed)} (got '{v}')"):
                knobs[f] = v
        lang = low(pick("target_language"))
        need(lang, f"{at}: target_language must resolve from overrides or defaults (it selects the warm-start KB page)")
        budget = budget_of(pick("budget"))
        need(budget is not None and budget > 0, f"{at}: budget must be a positive integer")
        need(pick("task") is None or isinstance(pick("task"), str), f"{at}: task must be a string")
        sig = c.get("signature")
        if axes and is_obj(sig) and set(sig) == set(axes):
            sig = [sig[a] for a in axes]
        if sig is not None and need(isinstance(sig, list) and sig, f"{at}: signature must be a non-empty array"):
            rank = len(sig) if rank is None else rank
            need(len(sig) == rank, f"{at}: signature rank {len(sig)} does not match "
                 f"{'deployment.signature_axes' if axes else 'the other configs'} ({rank})")
            for i, v in enumerate(sig):
                category = isinstance(axes, list) and i < len(axes) and axes[i] in categorical
                need(text(v) if category else is_int(v) and v >= 0,
                     f"{at}: signature requires non-negative integers for size axes and strings for declared "
                     "categorical axes; provide concrete values for symbolic sizes")
        ranges = c.get("signature_ranges")
        need(ranges is None or is_obj(ranges), f"{at}: signature_ranges must be an object keyed by axis name or index")
        for ax, r in obj0(ranges).items():
            index = axes.index(ax) if isinstance(axes, list) and ax in axes else int(ax) if str(ax).isdigit() else -1
            v = sig[index] if isinstance(sig, list) and 0 <= index < len(sig) else None
            need(is_int(v) and isinstance(r, list) and len(r) == 2 and all(is_int(x) for x in r) and r[0] <= v <= r[1],
                 f"{at}: signature[{ax}] lies outside signature_ranges['{ax}'] (a range is [lo, hi] integers)")
        ct = c.get("contract")
        need(ct is None or is_obj(ct), f"{at}: contract must be an object")
        for k in ("semantics", "graph"):
            need(not is_obj(ct) or ct.get(k) is None or is_obj(ct[k]), f"{at}: contract.{k} must be an object")
        need(c.get("incumbent") is None or is_obj(c.get("incumbent")), f"{at}: incumbent must be an object")
        w = c.get("workload_weight")
        need(w is None or (num(w) is not None and w >= 0), f"{at}: workload_weight must be a finite number >= 0")
        need(c.get("weight_source") is None or text(c.get("weight_source")), f"{at}: weight_source must be a non-empty string")
        need(c.get("priority") is None or is_int(c.get("priority")), f"{at}: priority must be an integer")
        cases = c.get("cases")
        if cases is not None:
            case_ids = [requested_case_id(row) for row in cases] if isinstance(cases, list) else []
            need(case_ids and all(case_ids) and len(case_ids) == len(set(case_ids)),
                 f"{at}: cases must contain distinct named cases")
        if kp not in metadata:
            source = Path(kp) / "meta.json"
            try:
                metadata[kp] = obj0(json.loads(source.read_text(encoding="utf-8"))) if kp and source.is_file() else {}
            except (OSError, ValueError) as exc:
                return None, [f"{at}: cannot read {source}: {exc}"]
        contract, missing = resolve_contract(c, metadata[kp])
        if not sig or not axes:
            missing.append("signature" if not sig else "signature_axes")
        if c.get("id") is None:
            named_signature = dict(zip(axes, sig)) if axes and isinstance(sig, list) and len(axes) == len(sig) else sig
            identity = canon([family_id, operator, gfx, target, named_signature, contract])
            cid = "cfg-" + hashlib.sha256(identity.encode()).hexdigest()[:24]
        configs.append({
            "id": cid, "kernel_path": kp.rstrip("/") or kp, "op_spec": obj0(c.get("op_spec")),
            "mode": knobs.get("mode", "optimize"), "target_language": lang, "budget": budget,
            "gpu_mode": knobs.get("gpu_mode", "pool"), "kb": {k: knobs[k] for k in KB_KNOBS if k in knobs},
            "task": pick("task") or "", "signature": list(sig) if isinstance(sig, list) else None,
            "contract": contract, "unresolved": missing, "signature_ranges": ranges, "cases": c.get("cases"),
            "incumbent": c.get("incumbent") if is_obj(c.get("incumbent")) else None,
            "workload_weight": num(w), "weight_source": text(c.get("weight_source")),
            "priority": c.get("priority") if is_int(c.get("priority")) else None,
        })
    ids = [c["id"] for c in configs if safe_id(c["id"])]
    for d in sorted({i for i in ids if ids.count(i) > 1}):
        errs.append(f"duplicate config id '{d}'")
    specialize = S.get("specialize_configs", [])
    if specialize == "all":
        specialize = ids
    need(isinstance(specialize, list) and all(safe_id(i) and i in ids for i in specialize)
         and len(set(specialize)) == len(specialize), 'specialize_configs must be "all" or distinct known config IDs')
    catalog = state.get("legacy_catalog")
    if catalog is not None:
        need(is_obj(catalog) and catalog.get("operator") == operator and isinstance(catalog.get("implementations"), list)
             and catalog.get("signature_axes") == axes, "legacy_catalog requires matching operator, axes and implementations[]")
        need(is_obj(state.get("legacy_sources", {})), "legacy_sources must map implementation IDs to source snapshots")
    prior = state.get("prior_manifest")
    if prior is not None and need(is_obj(prior), "prior_manifest must be an already-parsed object"):
        need(prior.get("workload_id") == workload_id, f"prior_manifest.workload_id must be '{workload_id}'")
        families = prior.get("families")
        if families is not None:
            need(isinstance(families, list) and any(obj0(f).get("family_id") == family_id for f in families),
                 "prior_manifest must contain the requested family")
        elif workload_id != family_id:
            need(isinstance(prior.get("entries"), list) and
                 any(obj0(e).get("family_id") == family_id for e in prior["entries"]),
                 "prior_manifest must identify the requested family")
        need(is_int(prior.get("revision")) and prior["revision"] > 0, "prior_manifest.revision must be a positive integer")
        need(isinstance(prior.get("artifacts"), list) and isinstance(prior.get("entries"), list),
             "prior_manifest needs artifacts[] and entries[]")
    if errs:
        return None, errs
    return {
        "family_id": family_id, "operator": operator, "description": text(S.get("description")) or "",
        "workload_id": workload_id, "specialize": set(specialize), "registry": None,
        "deployment": dep, "axes": axes, "gfx": gfx, "target": target, "initial_lanes": initial,
        "max_lanes_in": max_lanes, "replay_budget_in": replay_budget, "fallback": fb, "configs": configs,
        "prior": prior, "inventory_source": inventory,
    }, []


# ---- the search ----------------------------------------------------------------------------------

class Family:
    def __init__(self, state, ctx):
        self.state = state
        self.dir = str(state.get("family_dir") or "").rstrip("/")
        self.results = obj0(state.get("results"))
        self.lanes = [x for x in state.get("lanes") or [] if is_obj(x)]
        self.__dict__.update(ctx)
        args = obj0(state.get("args"))
        self.min_improve = fnum(args.get("min_improve"), 0.02, lambda x: x >= 0)
        self.noise_k = fnum(args.get("noise_k"), 2, lambda x: x > 0)
        self.repeats = round(fnum(args.get("noise_repeats"), 3, lambda x: x >= 2))
        self.by_id = {c["id"]: c for c in self.configs}
        self.import_errors = []
        self.registry_evidence = {}
        self.registry_targets = {}
        self.active_entries = {}
        self.tools = None
        self._partition()

    # partitions, prior candidates, budgets, representatives
    def contract_of(self, c):
        return c["contract"]

    def compatibility(self, p):
        return {"operator": self.operator, "contract": p["contract"], "adapter": p["adapter"],
                "target_product": self.target, "axes": self.axes,
                "categorical_axes": sorted(obj0(self.deployment).get("categorical_axes", []))}

    def _partition(self):
        parts = []
        for c in self.configs:
            key_obj = {"operator": self.operator, **self.contract_of(c), "target_language": c["target_language"], "mode": c["mode"],
                       "task": c["task"],
                       "rank": len(c["signature"]) if c["signature"] else None}
            key = f"unresolved:{c['id']}" if c["unresolved"] else canon(key_obj)
            p = next((x for x in parts if x["key"] == key), None)
            if not p:
                # The backend constrains generation, never eligibility for shared
                # search. Verify the actual callable and its package at export.
                adapter = None if c["unresolved"] else PACKAGE
                p = {"partition_id": f"p{len(parts) + 1}", "key": key, "contract": key_obj, "configs": [],
                     "adapter": adapter, "prior": []}
                parts.append(p)
            p["configs"].append(c)
        self.parts = parts
        self.part_of = {c["id"]: p for p in parts for c in p["configs"]}
        self.part_by_id = {p["partition_id"]: p for p in parts}

        prior = self.prior or {}
        info = next((v for v in prior.get("families", []) if obj0(v).get("family_id") == self.family_id), {})
        if info and (info.get("operator") != self.operator or info.get("signature_axes") != self.axes):
            prior = {}
            self.import_errors.append("prior operator or signature axes differ")
        self.prior_arts = {}
        for a in prior.get("artifacts") or []:
            if not (is_obj(a) and safe_id(a.get("artifact_id")) and text(a.get("entrypoint")) and text(a.get("source_path"))
                    and isinstance(a.get("preconditions", []), list)
                    and all(is_obj(q) for q in a.get("preconditions", []))):
                continue
            if self.registry and a.get("source_digest") in self.registry.revoked:
                self.import_errors.append(f"revoked prior artifact {a['artifact_id']}")
                continue
            sources = []
            if self.state.get("prior_manifest_dir") and text(a.get("path")):
                sources.append(Path(self.state["prior_manifest_dir"]) / a["path"])
            if text(a.get("abs_path")):
                sources.append(Path(a["abs_path"]))
            source = next((p for p in sources if p.is_absolute() and compatible_artifact(a, p)), None)
            if source is not None and obj0(a.get("build_identity")):
                self.prior_arts[a["artifact_id"]] = {**a, "abs_path": source.resolve().as_posix()}
            else:
                self.import_errors.append(f"missing or invalid prior artifact {a['artifact_id']}")
        self.prior_entries = [e for e in prior.get("entries") or [] if is_obj(e) and e.get("family_id") == self.family_id
                              and e.get("artifact_id") in self.prior_arts]
        for p in filter(self.shared, parts):
            pc = canon(self.contract_of(p["configs"][0]))
            for e in self.prior_entries:
                art = self.prior_arts[e["artifact_id"]]
                if (canon(e.get("contract")) == pc and e.get("target") and (not self.gfx or e.get("target") == self.gfx)
                        and art.get("language") == p["contract"]["target_language"]
                        and art.get("task", "") == p["contract"]["task"] and art.get("mode", "optimize") == p["contract"]["mode"]
                        and (not art.get("only_signature") or any(c["signature"] == art["only_signature"] for c in p["configs"]))
                        and e["artifact_id"] not in p["prior"]):
                    p["prior"].append(e["artifact_id"])
            if self.registry:
                self.load_registry(p)

        self.specialize = {i for i in self.specialize if self.shared(self.part_of[i])}
        self.replay_budget = self.replay_budget_in or 3 * len(self.configs)
        for p in parts:
            p["features"], p["distance"] = metric(p["configs"])
            p["boundary"] = farthest_pair(sorted(c["id"] for c in p["configs"]), p["distance"])
            remaining = [c for c in p["configs"] if c["id"] not in self.specialize]
            p["selection"] = (select_representatives(remaining, 0 if p["prior"] else self.initial_lanes) if self.shared(p) else
                              {"selected": [c["id"] for c in p["configs"]], "reasons": {}, "weighted": False, "features": []})
        self.reps = {i for p in parts for i in p["selection"]["selected"]}
        self.required_lanes = len(self.reps) + len(self.specialize)
        default_cap = 2 * sum(self.initial_lanes if self.shared(p) else len(p["configs"]) for p in parts)
        self.max_lanes = self.max_lanes_in or max(default_cap, self.required_lanes)

    def load_registry(self, p):
        exact, portable = [], []
        compatibility = self.compatibility(p)
        # Old registries indexed single-file artifacts by the export adapter.
        # Read those keys too, while keeping the language, ABI and task constraints.
        legacy = "python_reduction" if low(p["contract"].get("op_kind") or self.operator) in (
            "reduce", "reduction") else "python_single_file"
        keys = (compatibility, {**compatibility, "adapter": legacy})
        records = (row for key in keys for row in self.registry.candidates(key, self.gfx))
        for sid, artifact, target, signature, evidence, origin in records:
            aid = "registry-" + digest([compatibility, sid])
            if artifact.get("only_signature") and not any(c["signature"] == artifact["only_signature"] for c in p["configs"]):
                continue
            if aid not in self.prior_arts:
                if not compatible_artifact(artifact, artifact["abs_path"]):
                    self.import_errors.append(f"missing or corrupt registry artifact {aid}")
                    continue
                self.prior_arts[aid] = artifact
            self.registry_targets.setdefault(aid, set()).add(target)
            self.registry_evidence.setdefault((aid, target, canon(signature)), []).append((evidence, origin))
            if any(c["signature"] == signature for c in p["configs"]):
                exact.append(aid)
            else:
                portable.append(aid)
        p["prior"] = list(dict.fromkeys(p["prior"] + exact + portable))

    @staticmethod
    def shared(p):
        return bool(p["adapter"])

    def errors(self):
        if len(self.specialize) > self.replay_budget:
            return ["replay_budget cannot cover each required specialization's origin"]
        if self.required_lanes > self.max_lanes:
            return [f"the initial generation lanes ({self.required_lanes}) exceed max_lanes ({self.max_lanes})"]
        return []

    # the planner
    def plan_action(self):
        isolate = self.state.get("isolate") is True
        return {"type": "plan", "id": "plan", "inputs": {
            "FAMILY_ID": self.family_id, "OPERATOR": self.operator, "DESCRIPTION": self.description,
            "SPECIALIZE_CONFIGS": sorted(self.specialize),
            "DEPLOYMENT": self.deployment or {}, "SIGNATURE_AXES": self.axes or [],
            "EXPECTED_GFX": self.gfx or "unknown (each lane detects the GPU on-box)",
            "GPU_POOL_SIZE": self.state.get("gpu_count") or 1,
            "LEARNED_KB": "off" if isolate or any(c["kb"].get("use_learned_kb") == "false" for c in self.configs) else "on",
            "PARTITIONS": [{"partition_id": p["partition_id"], "config_ids": [c["id"] for c in p["configs"]],
                            "representatives": p["selection"]["selected"], "shared_search": self.shared(p)} for p in self.parts],
            "CONFIGS": [{k: c[k] for k in ("id", "mode", "target_language", "op_spec", "signature", "contract", "priority",
                                           "workload_weight", "weight_source")} | {"has_incumbent": bool(c["incumbent"])}
                        for c in self.configs],
        }}

    def groups(self):
        raw = self.results.get("plan:plan")
        groups = raw.get("groups") if is_obj(raw) and isinstance(raw.get("groups"), list) else []
        error = None
        seen = set()
        group_ids = set()
        if not groups:
            error = "planner returned no groups"
        for g in groups:
            if error:
                break
            if not is_obj(g) or not safe_id(text(g.get("group_id")) or "") or not isinstance(g.get("config_ids"), list) \
                    or not g["config_ids"]:
                error = "malformed group"
                break
            if g["group_id"] in group_ids:
                error = f"duplicate group id '{g['group_id']}'"
                break
            group_ids.add(g["group_id"])
            members = set()
            for i in g["config_ids"]:
                if not isinstance(i, str) or i not in self.by_id or i in members:
                    error = f"config '{i}' is unknown or repeated within a group"
                    break
                members.add(i)
                seen.add(i)
            if not error and len({self.part_of[i]["partition_id"] for i in g["config_ids"]}) > 1:
                error = f"group '{g['group_id']}' crosses a partition boundary"
        if not error and len(seen) != len(self.configs):
            error = "planner omitted a config"
        if error:
            groups = [{"group_id": p["partition_id"], "config_ids": [c["id"] for c in p["configs"]]} for p in self.parts]
        out = []
        for g in groups:
            hints = obj0(g.get("config_hints"))
            out.append({"group_id": text(g["group_id"]), "partition_id": self.part_of[g["config_ids"][0]]["partition_id"],
                        "config_ids": list(g["config_ids"]), "strategy": clip(g.get("strategy"), 600),
                        "reasoning": clip(g.get("reasoning"), 600),
                        "config_hints": {i: clip(hints.get(i), 400) for i in g["config_ids"] if clip(hints.get(i), 400)}})
        self.plan_error = error
        self.group_list = out
        self.group_of = {i: [g for g in out if i in g["config_ids"]] for i in self.by_id}

    def plan(self):
        return {
            "schema_version": 1, "family_id": self.family_id, "operator": self.operator,
            "source": "fallback" if self.plan_error else "planner", "fallback_reason": self.plan_error,
            "inventory": self.inventory_source,
            "configs": [{k: c[k] for k in ("id", "signature", "signature_ranges", "workload_weight", "weight_source",
                                           "priority", "budget", "unresolved")} for c in self.configs],
            "partitions": [{
                "partition_id": p["partition_id"], "contract": p["contract"], "config_ids": [c["id"] for c in p["configs"]],
                "shared_search": self.shared(p), "adapter": p["adapter"], "boundary": p["boundary"], "prior_artifacts": p["prior"],
                "representatives": p["selection"]["selected"], "representative_reasons": p["selection"]["reasons"],
                "weighted": p["selection"]["weighted"], "features": p["selection"]["features"]} for p in self.parts],
            "groups": self.group_list,
            "budget": {"initial_lanes": self.initial_lanes, "max_lanes": self.max_lanes, "replay_budget": self.replay_budget},
            "tolerance_policy": {"min_improve": self.min_improve, "k": self.noise_k, "repeats": self.repeats},
            "prior_revision": self.prior["revision"] if self.prior else None,
            "workload_id": self.workload_id, "specialize_configs": sorted(self.specialize),
            "strategy_registry_dir": self.registry.root.as_posix() if self.registry else None,
            "registry_watermark": self.registry.watermark if self.registry else None,
        }

    # lanes
    def siblings(self, c):
        return [{"id": x["id"], "signature": x["signature"]} for x in self.part_of[c["id"]]["configs"] if x["id"] != c["id"]]

    def task(self, c, specialized=False):
        hypotheses = self.group_of[c["id"]]
        sig = lambda x: f"[{', '.join(map(str, x['signature']))}]" if x["signature"] else ""
        sib = [x["id"] + sig(x) for x in self.siblings(c)] if self.shared(self.part_of[c["id"]]) and not specialized else []
        lines = [
            f"[Operator-family generation lane] family={self.family_id} operator={self.operator} config={c['id']} {sig(c)}",
            "Optimize only this exact signature. Shape-specific implementations are allowed." if specialized else "",
            f"siblings that will replay the callable you produce: {'; '.join(sib)}" if sib else "",
            "HARD REQUIREMENT: keep the entrypoint and its call signature unchanged and keep every shape value a runtime "
            "argument; never bake this config's shape into constants. State any precondition the kernel needs (for example "
            "an even M) in your final report." if sib else "",
            "Keep the public Python function and its private sources together in the editable implementation "
            "directory (normally kernel_src/). Use package-relative imports for helpers. The whole directory "
            "must load independently of this workspace." if sib else "",
            "Measure the proposed strategies within the lane budget using the caller's ABI and frozen benchmark. "
            "Report which alternatives were measured." if sib and any(g["strategy"] for g in hypotheses) else "",
            *[f"planner strategy hypothesis {g['group_id']}: {g['strategy']} {g['reasoning']} {g['config_hints'].get(c['id'], '')}".rstrip()
              for g in hypotheses if g["strategy"] or g["reasoning"] or c["id"] in g["config_hints"]],
            f"caller task: {c['task']}" if c["task"] else "",
        ]
        return "\n".join(x for x in lines if x)

    def lane_action(self, c, role):
        args = {"kernel_path": c["kernel_path"], "eval_dir": f"{self.dir}/configs/{c['id']}/{'freeze' if role == 'freeze' else 'lane'}",
                "mode": c["mode"], "target_language": c["target_language"], "budget": c["budget"], "gpu_mode": c["gpu_mode"],
                "op_spec": c["op_spec"], **c["kb"]}
        if self.gfx:
            args.update(expected_gfx=self.gfx, expected_target=self.target)
        if self.shared(self.part_of[c["id"]]):
            args["config_aware"] = "true"
            args["family_config"] = {"id": c["id"], "signature": c["signature"], "signature_axes": self.axes or []}
            if c.get("cases") is not None:
                args["family_config"]["cases"] = c["cases"]
        if role == "freeze":
            args.update(stop_after="benchmark", task=c["task"], family_repeats=self.repeats)
        elif role == "specialized":
            args["family_config"]["specialize"] = True
            args.update(task=self.task(c, specialized=True), family_repeats=self.repeats)
        elif self.shared(self.part_of[c["id"]]):
            args.update(task=self.task(c), family_siblings=self.siblings(c), family_repeats=self.repeats)
        else:
            args.update(task=self.task(c))
        return {"type": "lane", "id": c["id"], "role": role, "args": args}

    def judge_lanes(self):
        self.gen, self.frozen_info = {}, {}
        recs = {}
        for r in self.lanes:
            recs.setdefault(r.get("config_id"), []).append(r)
        order = {"freeze": 0, "representative": 1, "gap_fill": 2}
        for c in self.configs:
            mine = sorted(recs.get(c["id"], []), key=lambda r: order.get(r.get("role"), 3))
            for r in mine:
                if r.get("role") in ("representative", "gap_fill", "specialized") and c["id"] not in self.gen:
                    speedup = next((num(r.get(k)) for k in ("final_speedup", "final_weighted", "final_geomean")
                                    if num(r.get(k)) is not None), None)
                    vs = low(r.get("validation_status"))
                    status = ("lane_failed" if r.get("error") else "optimized" if vs == "accepted" and speedup is not None
                              and speedup > 1 and text(r.get("final_patch")) else vs or "invalid_result")
                    pcc = [x for x in r.get("per_case_candidates") or [] if is_obj(x)][:3]
                    self.gen[c["id"]] = {"role": r["role"], "eval_dir": text(r.get("eval_dir")), "error": r.get("error"),
                                         "status": status, "speedup_vs_stock": speedup, "final_patch": text(r.get("final_patch")),
                                         "final_patch_base": text(r.get("final_patch_base")),
                                         "report_path": text(r.get("report_path")), "timing_basis": text(r.get("timing_basis")),
                                         "workspace": text(r.get("workspace")), "per_case_candidates": pcc}
            for r in mine:
                info = self.freeze_record(c, r)
                self.frozen_info[c["id"]] = info
                if info["status"] == "frozen":
                    break

    def freeze_record(self, c, lane):
        def failed(reason):
            return {"status": "freeze_failed", "reason": reason}

        if lane.get("error") or not text(lane.get("workspace")) or not text(lane.get("commandment_path")):
            return failed(lane.get("error") or "missing frozen workspace or COMMANDMENT")
        if lane.get("role") == "freeze" and low(lane.get("validation_status")) != "frozen":
            return failed(text(lane.get("reason")) or "benchmark did not freeze")
        identity = obj0(lane.get("harness_identity"))
        hardware = obj0(identity.get("hardware"))
        gfx = low(hardware.get("gfx"))
        if (any(not HEX64.fullmatch(str(identity.get(k) or "")) for k in ("oracle_digest", "harness_digest", "protocol_digest"))
                or lane.get("oracle_digest") != identity["oracle_digest"] or not re.fullmatch(r"gfx[0-9a-f]+", gfx)
                or (self.gfx and self.gfx != gfx) or not obj0(identity.get("runtime"))):
            return failed("missing or incompatible frozen oracle, harness, protocol, hardware or runtime identity")
        basis = text(lane.get("timing_basis"))
        if not basis or low(basis) == "unknown":
            return failed("missing frozen timing basis")
        if lane.get("family_signature") != c["signature"] or not self.axes or lane.get("signature_axes") != self.axes:
            return failed("measured signature or signature axes differ from the requested config")
        raw_cases = lane.get("baseline_per_case")
        samples = lane.get("baseline_repeats")
        if not isinstance(raw_cases, list) or not raw_cases or not isinstance(samples, list):
            return failed("missing frozen cases or repeated stock timings")
        runs = {row["case_id"]: row.get("ms") for row in samples if is_obj(row) and text(row.get("case_id"))}
        if len(runs) != len(samples) or len(samples) != len(raw_cases):
            return failed("baseline repeats must cover every case exactly once")
        if c.get("cases") and set(runs) != {requested_case_id(row) for row in c["cases"]}:
            return failed("frozen cases differ from the requested cases")
        cases = {}
        for row in raw_cases:
            name = text(obj0(row).get("name"))
            if obj0(row).get("signature") != c["signature"]:
                return failed("a frozen case measured a different signature")
            ms = runs.get(name)
            if not name or name in cases or not isinstance(ms, list) or len(ms) < self.repeats or not all(pos(v) for v in ms):
                return failed("missing, duplicate or insufficient repeated timings for a frozen case")
            stock = median(ms)
            weight, count = row.get("weight"), row.get("count")
            if any(v is not None and (num(v) is None or v < 0) for v in (weight, count)):
                return failed("invalid frozen case weight or count")
            cases[name] = {"stock_ms": stock, "count": count if count is not None else weight / stock if weight is not None else None,
                           "weight": weight, "observed_count": count, "stock_repeats_ms": ms}
        counts = [v["count"] for v in cases.values()]
        if any(v is not None for v in counts) and (None in counts or sum(counts) <= 0):
            return failed("incomplete or zero-total workload weights")
        return {"status": "frozen", "eval_dir": text(lane.get("eval_dir")), "workspace": lane["workspace"],
                "commandment_path": lane["commandment_path"], "oracle_digest": identity["oracle_digest"],
                "harness_identity": identity, "gfx": gfx, "timing_basis": basis, "cases": cases,
                "tolerance": noise_band(samples, self.min_improve, self.noise_k, self.repeats, cases)}

    def frozen(self, cid):
        return obj0(self.frozen_info.get(cid)).get("status") == "frozen"

    def eps(self, cid):
        return self.frozen_info[cid]["tolerance"]["epsilon"] if self.frozen(cid) else self.min_improve

    # candidates
    def artifact_error(self, a, d):
        rel = text(a.get("source_path")) or ""
        path = Path(text(a.get("file")) or ".")
        if not path.resolve().is_relative_to(Path(d).resolve()):
            return f"artifact file must live under {d}"
        if not HEX64.fullmatch(str(a.get("source_digest") or "")):
            return "artifact source_digest is not a sha256 hex digest"
        if self.registry and a["source_digest"] in self.registry.revoked:
            return "artifact has been revoked"
        if not text(a.get("entrypoint")):
            return "artifact has no entrypoint"
        if not obj0(a.get("build_identity")):
            return "artifact has no build identity"
        if not rel or Path(rel).is_absolute() or "\\" in rel or rel.startswith("/") or ".." in Path(rel).parts:
            return "artifact source_path must be relative to the workspace"
        return artifact_file_error(a, path)

    def artifact_of(self, a, p):
        return {"file": a["file"].strip(), "source_path": a["source_path"].strip(), "entrypoint": a["entrypoint"].strip(),
                "source_digest": a["source_digest"], "build_identity": obj0(a.get("build_identity")),
                "adapter": a.get("adapter", artifact_format(a["file"])),
                "language": p["contract"]["target_language"]}

    def sibling_for(self, origin, p, preconditions):
        pool = sorted(c["id"] for c in p["configs"] if c["id"] != origin and self.frozen(c["id"])
                      and self.frozen_info[c["id"]]["gfx"] == self.frozen_info[origin]["gfx"]
                      and not precondition_failure(preconditions, c["signature"], self.axes))
        best = None
        for i in pool:
            if best is None or p["distance"](origin, i) > p["distance"](origin, best):
                best = i
        return best

    def build_candidates(self):
        cands = []
        for p in filter(self.shared, self.parts):
            for aid in p["prior"]:
                a = self.prior_arts[aid]
                registered = aid in self.registry_targets
                targets = self.registry_targets.get(aid) or {e["target"] for e in self.prior_entries if e["artifact_id"] == aid}
                candidate_id = f"prior.{aid}.{p['partition_id']}"
                if not registered:
                    for c in p["configs"]:
                        if self.frozen(c["id"]) and self.prior_entry(aid, c):
                            self.active_entries[c["id"]] = candidate_id
                cands.append({"candidate_id": candidate_id, "partition_id": p["partition_id"],
                              "origin": "registry" if registered else "prior_manifest", "origin_config": None, "status": "prior",
                              "eligible": [c["id"] for c in p["configs"] if self.frozen(c["id"])
                                           and self.frozen_info[c["id"]]["gfx"] in targets
                                           and (not a.get("only_signature") or a["only_signature"] == c["signature"])],
                              **{k: a[k] for k in ("only_signature", "guards", "default_strategy", "parts") if k in a},
                              "preconditions": [x for x in a.get("preconditions") or [] if is_obj(x)],
                              "artifact": {"file": a["abs_path"], "source_path": a["source_path"], "entrypoint": a["entrypoint"],
                                           "source_digest": a["source_digest"], "build_identity": obj0(a.get("build_identity")),
                                           "adapter": a["adapter"], "language": p["contract"]["target_language"],
                                           "prior_artifact_id": aid}})
        lane_order = [c["id"] for c in self.configs if obj0(self.gen.get(c["id"])).get("role") in ("representative","specialized")]
        lane_order += [r["config_id"] for r in self.lanes if r.get("role") == "gap_fill" and r.get("config_id") in self.gen]
        self.exports = []
        self.import_catalog(cands)
        for cid in lane_order:
            p, L = self.part_of[cid], self.gen[cid]
            if not self.shared(p) or not self.frozen(cid) or not L["workspace"] or L["status"] == "lane_failed":
                continue
            base = {"partition_id": p["partition_id"], "origin_config": cid, "status": "pending", "eligible": [],
                    "preconditions": [], "artifact": None, "generality": None, "reason": None}
            if L["role"] == "specialized":
                base["only_signature"] = self.by_id[cid]["signature"]
            fresh = []
            if L["status"] == "optimized":
                fresh.append({**base, "candidate_id": f"{cid}.final", "origin": "lane_final",
                              "source": {"workspace": L["workspace"], "patch": L["final_patch"], "round": None,
                                         "base_commit": L["final_patch_base"]}})
            for i, pc in enumerate(L["per_case_candidates"]):
                if str(pc.get("patch") or "").startswith("/"):
                    fresh.append({**base, "candidate_id": f"{cid}.case{i + 1}", "origin": "lane_per_case",
                                  "source": {"workspace": L["workspace"], "patch": pc["patch"],
                                             "round": pc.get("round") if is_int(pc.get("round")) else None,
                                             "base_commit": pc.get("base_commit")}})
            probe_owners = {}
            for x in fresh:
                self.judge_export(x, p, probe_owners)
                cands.append(x)
        self.cands = cands
        self._dedupe()

    def recover_incumbents(self, selections):
        """Bind a retained external incumbent to actual bytes before publishing its route."""
        jobs = []
        for c in self.configs:
            cid = c["id"]
            inc = c.get("incumbent")
            if not inc or not self.frozen(cid) or selections[cid]["status"] == "selected":
                continue
            p = self.part_of[cid]
            if (not self.shared(p) or not text(inc.get("file"))
                    or not text(inc.get("source_path")) or not text(inc.get("entrypoint"))
                    or not compatible_artifact(inc, inc["file"])):
                continue
            # An already verified prior candidate for these exact bytes can be carried forward.
            existing = next((x for x in self.cands if self.pass_on(x, c) and x["status"] in USABLE
                             and x["artifact"]["source_digest"] == inc["source_digest"]
                             and x["artifact"]["entrypoint"] == inc["entrypoint"]), None)
            if existing:
                selections[cid]["retained_candidate"] = existing["candidate_id"]
                continue
            artifact = self.artifact_of(inc, p)
            if not artifact["build_identity"]:
                artifact["build_identity"] = {"environment": self.frozen_info[cid]["harness_identity"]["runtime"]}
            candidate = {"candidate_id": f"{cid}.incumbent", "origin_config": cid, "partition_id": p["partition_id"],
                         "artifact": artifact, "origin": "incumbent", "status": "shape_specialized",
                         "only_signature": c["signature"], "eligible": [cid], "preconditions": []}
            key = self.cell(candidate, c)
            measured = next((r for x in self.cands if (r := self.pass_on(x, c)) and r.get("incumbent_ms")), None)
            if measured:
                # The challenger replay already verified the incumbent's own execution receipts.
                pcs = []
                for row in measured["per_case"]:
                    samples = row.get("incumbent_samples_ms")
                    pc = {k: row[k] for k in ("case_id", "baseline_ms", "stock_ms", "repeats", "incumbent_ms")}
                    pc.update(candidate_ms=row["incumbent_ms"], candidate_cv=None)
                    if samples:
                        pc.update(candidate_samples_ms=samples, incumbent_samples_ms=samples,
                                  candidate_cv=stdev(samples) / (sum(samples) / len(samples)))
                    pcs.append(pc)
                result = {**measured, "per_case": pcs, "candidate_ms": measured["incumbent_ms"],
                          "speedup": measured["stock_ms"] / measured["incumbent_ms"], "speedup_vs_reference": 1,
                          "executed_source_sha256": inc["source_digest"], "correctness_source_sha256": inc["source_digest"],
                          "timing_source_sha256": inc["source_digest"], "reused": "incumbent_measurement"}
                result.pop("guard_checks", None)
            elif f"replay:{key}" in self.results:
                result = self.judge_replay(candidate, c, self.results[f"replay:{key}"], from_file=True)
            else:
                if self.replay_used + len(jobs) < self.replay_budget:
                    jobs.append(self.replay_action(candidate, {**c, "incumbent": None}))
                continue
            self.cell_results[key] = result
            self.cands.append(candidate)
            self.cand_by_id[candidate["candidate_id"]] = candidate
            if result["status"] == "pass":
                selections[cid]["retained_candidate"] = candidate["candidate_id"]
        return jobs

    def import_catalog(self, cands):
        """Older catalogs contain patches, never dispatchable receipts."""
        catalog = obj0(self.state.get("legacy_catalog"))
        for i, entry in enumerate(catalog.get("implementations", [])):
            key = text(obj0(entry).get("implementation_id"))
            item = obj0(entry)
            artifact = obj0(item.get("artifact"))
            source = obj0(self.state.get("legacy_sources", {}).get(key))
            workspace = source.get("workspace") or item.get("workspace")
            if not workspace and text(item.get("eval_dir")):
                workspace = str(Path(item["eval_dir"]) / "workspace")
            base = source.get("base_commit") or item.get("base_commit") or artifact.get("base_commit")
            patch = text(artifact.get("path"))
            if (not key or artifact.get("kind") != "lane_patch" or not patch or not Path(patch).is_file()
                    or not text(workspace) or not Path(workspace).is_dir()
                    or not re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})", str(base))):
                self.import_errors.append(f"legacy entry {key or i}: missing patch, workspace or recorded base")
                continue
            exact = obj0(item.get("coverage")).get("exact")
            matches = [c for c in self.configs if self.frozen(c["id"]) and self.shared(self.part_of[c["id"]])
                       and item.get("backend") == c["target_language"] and item.get("mode", "optimize") == c["mode"]
                       and isinstance(exact, list) and c["signature"] in exact
                       and all(c["contract"].get(k) == v for k, v in obj0(item.get("contract")).items())]
            if len(matches) != 1:
                self.import_errors.append(f"legacy entry {key}: missing or ambiguous compatible signature")
                continue
            c = matches[0]
            p = self.part_of[c["id"]]
            candidate = {"candidate_id": f"legacy.{i}", "partition_id": p["partition_id"], "origin": "legacy_catalog",
                         "origin_config": c["id"], "only_signature": c["signature"], "status": "pending",
                         "eligible": [], "preconditions": [], "artifact": None, "legacy_id": key,
                         "source": {"workspace": workspace, "base_commit": base, "patch": patch, "round": None}}
            self.judge_export(candidate, p, {})
            cands.append(candidate)

    def judge_export(self, cand, p, probe_owners):
        origin = self.by_id[cand["origin_config"]]
        d = f"{self.dir}/artifacts/{cand['candidate_id']}"
        key = f"export:{cand['candidate_id']}"
        if not re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})", str(cand["source"]["base_commit"] or "")):
            cand.update(status="export_failed", reason="missing verified patch base commit")
            return
        if key not in self.results:
            self.exports.append({"type": "export", "id": cand["candidate_id"], "lock": origin["id"], "inputs": {
                "CANDIDATE_ID": cand["candidate_id"], "ADAPTER": p["adapter"], "TARGET_LANGUAGE": origin["target_language"],
                "OP_SPEC": origin["op_spec"], "SIGNATURE_AXES": self.axes or [], "LANE_WORKSPACE": cand["source"]["workspace"],
                "PATCH": cand["source"]["patch"], "BASE_COMMIT": cand["source"]["base_commit"], "ARTIFACT_DIR": d}})
            return
        R = obj0(self.results[key])
        a = obj0(R.get("artifact"))
        why = (clip(R.get("reason"), 400) or "exporter returned no artifact") if R.get("exported") is not True \
            else self.artifact_error(a, d)
        if why:
            cand.update(status="export_failed", reason=why)
            return
        pres = R.get("preconditions")
        if not isinstance(pres, list) or any(not is_obj(q) or set(q) - {"axis","min","max","multiple_of"} for q in pres):
            cand.update(status="export_failed", reason="invalid artifact preconditions")
            return
        failure = precondition_failure(pres, origin["signature"], self.axes)
        if failure:
            cand.update(status="export_failed", reason=f"representative violates artifact precondition: {failure}")
            return
        if cand.get("only_signature"):
            cand.update(artifact=self.artifact_of(a, p), preconditions=pres, status="shape_specialized",
                        eligible=[origin["id"]], generality={"status": "exact_only"})
            return
        sib = self.sibling_for(origin["id"], p, pres)
        gkey = f"generality:{cand['candidate_id']}"
        cand.update(artifact=self.artifact_of(a, p), preconditions=pres)
        # Final and per-case exports of the same lane often resolve to the same
        # verified bytes. Only the canonical one needs the identical sibling probe.
        if sib:
            probe_key = (sib, self.art_key(cand, self.replay_build(cand)))
            owner = probe_owners.setdefault(probe_key, cand["candidate_id"])
            if owner != cand["candidate_id"] and gkey not in self.results:
                cand.update(status="duplicate", reason=f"same artifact as {owner}")
                return
        if sib and gkey not in self.results:
            fz = self.frozen_info[sib]
            self.exports.append({"type": "generality", "id": cand["candidate_id"], "lock": sib, "inputs": {
                "ARTIFACT": a, "CONFIG": {"config_id": sib, "signature": self.by_id[sib]["signature"],
                                         "signature_axes": self.axes, "workspace": fz["workspace"], "commandment_path": fz["commandment_path"],
                                         "harness_identity": fz["harness_identity"], "oracle_digest": fz["oracle_digest"]},
                "EVIDENCE_DIR": f"{d}/generality/{sib}"}})
            return
        probe = obj0(self.results.get(gkey))
        gen = "not_applicable" if not sib else "fail"
        reason = clip(probe.get("reason"), 400)
        if (sib and probe.get("status") == "pass" and probe.get("config_id") == sib and probe.get("executed_source_sha256") == a["source_digest"]
                and probe.get("oracle_digest") == self.frozen_info[sib]["oracle_digest"]):
            try:
                read_execution_receipts(Path(d) / "generality" / sib, a, 0)
                gen = "pass"
            except ValueError as exc:
                reason = str(exc)
        cand.update(status="shape_specialized" if gen == "fail" else "exported",
                    generality={"status": gen, "config_id": sib, "reason": reason},
                    eligible=[origin["id"]] if gen == "fail" else [c["id"] for c in p["configs"]
                              if not self.frozen(c["id"]) or self.frozen_info[c["id"]]["gfx"] == self.frozen_info[origin["id"]]["gfx"]])
        if gen == "fail":
            cand["only_signature"] = origin["signature"]

    @staticmethod
    def art_key(x, build=None):
        a = x["artifact"]
        return canon([a["source_digest"], a["entrypoint"], x["partition_id"], a.get("adapter"),
                      a["build_identity"] if build is None else build,
                      x["preconditions"], x.get("only_signature"), x.get("guards"), x.get("default_strategy")])

    def replay_build(self, cand):
        """Compare equivalent descriptions of a source-only build within this run.

        Keep the original records for publication and for exact prior-receipt matching.
        """
        a = cand["artifact"]
        build = a["build_identity"]
        if a.get("adapter") not in (*LEGACY, PACKAGE) or not obj0(build.get("environment")):
            return build
        origin = self.frozen_info.get(cand.get("origin_config"), {})
        runtime = obj0(origin.get("harness_identity")).get("runtime")
        if not is_obj(runtime) or not is_obj(build.get("dependencies", {})):
            return build
        normalized = dict(build)
        deps = dict(normalized.pop("dependencies", {}))
        for field in ("hip", "numpy", "torch", "triton"):
            if field in normalized:
                if field in deps and deps[field] != normalized[field]:
                    return build
                deps[field] = normalized.pop(field)
        # Older exporters sometimes recorded HIP only on one of two equivalent exports.
        # The frozen runtime supplies the value when the exporter didn't specify one.
        if runtime.get("hip"):
            deps.setdefault("hip", runtime["hip"])
        if deps:
            normalized["dependencies"] = deps
        if normalized.get("target_language") == a.get("language"):
            normalized.pop("target_language", None)
        # Recognize only descriptions of the same absent build step. Other text, build
        # options, dependency versions and unfamiliar metadata remain part of the key.
        no_build = r"none(?:\s*\(pure python(?:,\s*eager(?: torch)?)?(?:;\s*no jit/compiled extension)?\))?"
        if isinstance(normalized.get("build"), str) and re.fullmatch(no_build, normalized["build"].strip(), re.I):
            normalized.pop("build")
        return normalized

    def _dedupe(self):
        seen = {}
        for x in self.cands:
            if not x.get("artifact") or x["status"] not in USABLE:
                continue
            key = (self.art_key(x, self.replay_build(x)), frozenset(x["eligible"]))
            if key in seen:
                owner = seen[key]
                if x.get("origin") == "registry":
                    owner["registry_id"] = x["artifact"]["prior_artifact_id"]
                x.update(status="duplicate", reason=f"same artifact as {owner['candidate_id']}", eligible=[])
            else:
                seen[key] = x

    # replays
    def clean_cases(self, payload, frozen):
        if not isinstance(payload, list) or len(payload) != len(frozen["cases"]):
            return None
        rows = {}
        for row in payload:
            cid = text(obj0(row).get("case_id"))
            if (cid not in frozen["cases"] or cid in rows or not pos(row.get("baseline_ms"))
                    or not pos(row.get("candidate_ms")) or not is_int(row.get("repeats"))
                    or row["repeats"] != self.repeats or num(row.get("candidate_cv")) is None or row["candidate_cv"] < 0):
                return None
            rows[cid] = {k: row[k] for k in ("case_id", "baseline_ms", "candidate_ms", "repeats", "candidate_cv",
                                             "incumbent_ms", "branch") if k in row}
            for name in ("candidate", "incumbent"):
                field = name + "_samples_ms"
                if field in row:
                    samples = row[field]
                    if (not isinstance(samples, list) or len(samples) != self.repeats or not all(pos(v) for v in samples)
                            or not pos(row.get(name + "_ms")) or not math.isclose(median(samples), row[name + "_ms"], rel_tol=1e-6)):
                        return None
                    rows[cid][field] = samples
            rows[cid]["stock_ms"] = frozen["cases"][cid]["stock_ms"]
        return [rows[cid] for cid in frozen["cases"]]

    @staticmethod
    def composition_evidence(cand, rows, checks):
        parts = set(cand.get("parts") or [])
        if not parts or {pc.get("branch") for pc in rows} != parts or not isinstance(checks, list):
            return False
        if not all(is_obj(x) and x.get("correct") is True and x.get("branch") in parts for x in checks):
            return False
        boundaries = set()
        for check in checks:
            if check.get("kind") != "boundary":
                continue
            i, matched = check.get("guard_index"), check.get("matched")
            if not is_int(i) or not 0 <= i < len(cand["guards"]) or not isinstance(matched, bool):
                return False
            if matched and check["branch"] != cand["guards"][i]["strategy"]:
                return False
            boundaries.add((i, matched))
        required = {(i, matched) for i in range(len(cand["guards"])) for matched in (False, True)}
        return boundaries == required and any(
            x.get("kind") == "fallback" and x["branch"] == cand["default_strategy"] for x in checks)

    def judge_replay(self, cand, c, R, *, from_file=False):
        evidence_dir = None
        if from_file and low(obj0(R).get("status")) == "pass" and "result_path" not in R:
            return {"status": "error", "reason": "fresh replay is missing its on-disk result_path"}
        if is_obj(R) and "result_path" in R:
            expected = Path(self.dir) / "replay" / cand["candidate_id"] / c["id"] / "result.json"
            try:
                if Path(R["result_path"]).resolve() != expected.resolve():
                    raise ValueError("unexpected result_path")
                R = json.loads(expected.read_text(encoding="utf-8"))
                evidence_dir = expected.parent
            except (OSError, ValueError, TypeError) as exc:
                return {"status": "error", "reason": f"cannot read replay evidence: {exc}"}
        if not is_obj(R):
            return {"status": "error", "reason": "replayer returned nothing"}
        st = low(R.get("status"))
        if st != "pass":
            return {"status": st if st in ("fail_correctness", "fail_build") else "error",
                    "reason": clip(R.get("reason"), 400) or f"replay status '{st}'"}
        hashes = ("executed_source_sha256", "correctness_source_sha256", "timing_source_sha256")
        digest = cand["artifact"]["source_digest"]
        if any(R.get(k) != digest for k in hashes):
            return {"status": "error", "reason": "source binding mismatch for correctness or timing"}
        if evidence_dir is not None:
            try:
                read_execution_receipts(evidence_dir, cand["artifact"], self.repeats)
            except ValueError as exc:
                return {"status": "error", "reason": str(exc)}
        frozen = self.frozen_info[c["id"]]
        od = frozen["oracle_digest"]
        if R.get("oracle_digest") != od or R.get("harness_identity") != frozen["harness_identity"]:
            return {"status": "error", "reason": "the replay ran a different oracle, harness, protocol, hardware or runtime"}
        if R.get("timing_basis") != frozen["timing_basis"]:
            return {"status": "error", "reason": "replay timing basis differs from the frozen benchmark"}
        pc = self.clean_cases(R.get("per_case"), frozen)
        if not pc:
            return {"status": "error", "reason": "pass without positive per-case timings, variation and repeats for every frozen case"}
        if cand.get("guards") and not self.composition_evidence(cand, pc, R.get("guard_checks")):
            return {"status": "error", "reason": "missing observed composition branches, guard boundaries or fallback"}
        if cand.get("guards") and evidence_dir is not None:
            try:
                read_branch_receipts(evidence_dir, cand, pc, R["guard_checks"])
            except ValueError as exc:
                return {"status": "error", "reason": str(exc)}
        cases = frozen["cases"]
        stock = absolute_time(pc, "stock_ms", cases)
        candidate = absolute_time(pc, "candidate_ms", cases)
        incumbent = c.get("incumbent")
        inc_digest = obj0(incumbent).get("source_digest")
        inc_hashes = ("incumbent_correctness_source_sha256", "incumbent_timing_source_sha256")
        reference, inc = "stock", None
        incumbent_reason = text(R.get("incumbent_reason"))
        if incumbent is not None:
            reference = "incumbent_unavailable"
            if (incumbent.get("adapter") in (*LEGACY, PACKAGE) and HEX64.fullmatch(str(inc_digest or ""))
                    and all(R.get(k) == inc_digest for k in inc_hashes) and all(pos(r.get("incumbent_ms")) for r in pc)):
                try:
                    if evidence_dir is not None:
                        read_execution_receipts(evidence_dir / "incumbent", incumbent, self.repeats)
                    reference, inc = "incumbent", absolute_time(pc, "incumbent_ms", cases)
                except ValueError as exc:
                    incumbent_reason = str(exc)
            if inc is None:
                for row in pc:
                    row.pop("incumbent_ms", None)
        return {"status": "pass", "per_case": pc, "speedup": stock / candidate, "stock_ms": stock,
                "candidate_ms": candidate, "incumbent_ms": inc, "reference": reference,
                "incumbent_reason": (incumbent_reason or "no verified incumbent measurements")
                if reference == "incumbent_unavailable" else None,
                "speedup_vs_reference": (inc or stock) / candidate if reference != "incumbent_unavailable" else None,
                "timing_basis": frozen["timing_basis"], "oracle_digest": od, "harness_identity": frozen["harness_identity"],
                **{k: R[k] for k in hashes}, **({k: R[k] for k in inc_hashes} if inc is not None else {}),
                **({"guard_checks": R["guard_checks"]} if cand.get("guards") else {})}

    def prior_entry(self, aid, c):
        return next((x for x in self.prior_entries if x["artifact_id"] == aid and x.get("signature") == c["signature"]
                     and canon(x.get("contract")) == canon(self.contract_of(c))
                     and x.get("target") == self.frozen_info[c["id"]]["gfx"]), None)

    def case_identity(self, c):
        cases = self.frozen_info[c["id"]]["cases"]
        op = c["op_spec"]
        inputs = {k: op[k] for k in ("inputs", "cases", "tolerances", "stock_digest", "seed") if k in op}
        return digest([self.axes, c["signature"], c.get("cases"), inputs,
                       {k: [v["weight"], v["observed_count"]] for k, v in cases.items()}])

    def prior_evidence(self, cand, c):
        """Recheck prior receipts using the receiving workload's frozen measurements."""
        aid = cand["artifact"].get("prior_artifact_id")
        if not aid:
            return None
        entry = self.prior_entry(aid, c)
        if entry:
            result = self.check_receipt(cand, c, obj0(entry.get("evidence")))
            if result:
                return {**result, "reused": "prior_manifest", "verified_by": entry["evidence"].get("verified_by")}
        key = (cand.get("registry_id", aid), self.frozen_info[c["id"]]["gfx"], canon(c["signature"]))
        for ev, origin in self.registry_evidence.get(key, []):
            result = self.check_receipt(cand, c, ev)
            if result:
                return {**result, "reused": "registry", "verified_by": origin}
        return None

    def check_receipt(self, cand, c, ev):
        if ev.get("case_identity") != self.case_identity(c):
            return None
        if (not ev or ev.get("receipt_version") != RECEIPT_VERSION or ev.get("entrypoint") != cand["artifact"]["entrypoint"]
                or ev.get("repeats") != self.repeats or not ev.get("build_identity") or ev["build_identity"] != cand["artifact"]["build_identity"]
                or ev.get("incumbent") != c.get("incumbent")):
            return None
        incumbent = c.get("incumbent")
        if incumbent and (not text(incumbent.get("file")) or not compatible_artifact(incumbent, incumbent["file"])):
            return None
        result = self.judge_replay(cand, c, {**ev, "status": "pass"})
        return result if result["status"] == "pass" else None

    def evidence(self, cand, c, r):
        return {"receipt_version": RECEIPT_VERSION, "entrypoint": cand["artifact"]["entrypoint"],
                "case_identity": self.case_identity(c), "repeats": self.repeats,
                "build_identity": cand["artifact"]["build_identity"], "incumbent": c.get("incumbent"),
                **{k: r[k] for k in ("reference", "incumbent_ms", "speedup_vs_reference", "per_case",
                                     "oracle_digest", "harness_identity", "timing_basis", "executed_source_sha256",
                                     "correctness_source_sha256", "timing_source_sha256", "incumbent_correctness_source_sha256",
                                     "incumbent_timing_source_sha256", "guard_checks") if k in r}}

    def observations(self, revision):
        for x in self.cands:
            if x["status"] not in USABLE:
                continue
            p = self.part_by_id[x["partition_id"]]
            artifact = {k: v for k, v in x["artifact"].items() if k != "prior_artifact_id"}
            artifact.update(preconditions=x["preconditions"], task=p["contract"]["task"], mode=p["contract"]["mode"])
            artifact.update({k: x[k] for k in ("only_signature", "guards", "default_strategy", "parts") if k in x})
            for cid in x["eligible"]:
                c = self.by_id[cid]
                r = self.pass_on(x, c)
                if not r:
                    continue
                origin = {"workload_id": self.workload_id, "family_id": self.family_id, "revision": revision,
                          "config_id": cid, "run": self.dir, "candidate_id": x["candidate_id"],
                          "source": x.get("source"), "reused": r.get("reused"),
                          "stock_samples_ms": {k: v["stock_repeats_ms"] for k, v in self.frozen_info[cid]["cases"].items()}}
                yield (self.compatibility(p), self.frozen_info[cid]["gfx"], c["signature"],
                       artifact, self.evidence(x, c, r), origin)

    def cell(self, cand, c):
        return f"{cand['candidate_id']}@{c['id']}"

    def schedule_replays(self):
        """Resolve every cell the waves reach; return the replay jobs still to run within replay_budget."""
        self.cell_results, self.untested, todo = {}, [], []
        self.replay_used = sum(1 for k in self.results if k.startswith("replay:"))
        self.cand_by_id = {x["candidate_id"]: x for x in self.cands}

        def request(cand, c):
            key = self.cell(cand, c)
            if key in self.cell_results or any(t[0] == key for t in todo) or any(u["cell"] == key for u in self.untested):
                return
            if f"replay:{key}" in self.results:
                self.cell_results[key] = self.judge_replay(cand, c, self.results[f"replay:{key}"], from_file=True)
                return
            pre = precondition_failure(cand["preconditions"], c["signature"], self.axes)
            known = {"status": "precondition_skip", "reason": pre} if pre else self.prior_evidence(cand, c)
            if known:
                self.cell_results[key] = known
            elif self.replay_used + len(todo) < self.replay_budget:
                todo.append((key, cand, c))
            else:
                self.untested.append({"cell": key, "candidate_id": cand["candidate_id"], "config_id": c["id"],
                                      "reason": "replay_budget exhausted"})

        def resolved(cand, cid):
            key = f"{cand['candidate_id']}@{cid}"
            return key in self.cell_results or any(u["cell"] == key for u in self.untested)

        # Reserve one replay for every independent lane before any optional siblings or per-case patches.
        reserved = set()
        for cand in self.cands:
            cid = cand.get("origin_config")
            if (cid and cid not in reserved and self.gen.get(cid, {}).get("role") == "specialized"
                    and cand["origin"] in ("lane_final", "lane_per_case") and cand["status"] in USABLE):
                request(cand, self.by_id[cid])
                reserved.add(cid)
        for cid, candidate_id in self.active_entries.items():
            request(self.cand_by_id[candidate_id], self.by_id[cid])
        # Give verified exact keys first access to the replay budget when their evidence has gone stale.
        for cand in self.cands:
            if cand["status"] != "prior":
                continue
            aid = cand.get("registry_id", cand["artifact"]["prior_artifact_id"])
            for cid in cand["eligible"]:
                c = self.by_id[cid]
                if (aid, self.frozen_info[cid]["gfx"], canon(c["signature"])) in self.registry_evidence:
                    request(cand, c)
        for cand in self.cands:
            if cand["status"] not in USABLE or not cand["eligible"] or not cand.get("artifact"):
                continue
            p = self.part_by_id[cand["partition_id"]]
            eligible = []
            for i in cand["eligible"]:
                if self.frozen(i):
                    c = self.by_id[i]
                    key = self.cell(cand, c)
                    if precondition_failure(cand["preconditions"], c["signature"], self.axes) or f"replay:{key}" in self.results:
                        request(cand, c)
                    else:
                        cached = self.prior_evidence(cand, c)
                        if cached:
                            self.cell_results[key] = cached
                    if not precondition_failure(cand["preconditions"], c["signature"], self.axes):
                        eligible.append(i)
            first = [i for i in dict.fromkeys([cand["origin_config"], *farthest_pair(sorted(eligible), p["distance"])])
                     if i in eligible]
            if cand.get("origin") in ("prior_manifest", "registry"):
                first = eligible
            for i in first:
                request(cand, self.by_id[i])
            if all(resolved(cand, i) for i in first) and any(
                    self.pass_on(cand, self.by_id[i]) and beats(self.pass_on(cand, self.by_id[i])["speedup"], self.eps(i))
                    for i in eligible):
                for i in eligible:
                    if self.frozen(i):
                        request(cand, self.by_id[i])
            for i in cand["eligible"]:
                key = self.cell(cand, self.by_id[i])
                if not resolved(cand, i) and not any(t[0] == key for t in todo):
                    self.untested.append({"cell": key, "candidate_id": cand["candidate_id"], "config_id": i,
                                          "reason": "first replay wave did not expand" if self.frozen(i) else "freeze failed"})
        for u in self.untested:
            u.pop("cell")
        return [self.replay_action(cand, c) for _, cand, c in todo]

    def replay_action(self, cand, c):
        fz = self.frozen_info[c["id"]]
        a = cand["artifact"]
        return {"type": "replay", "id": self.cell(cand, c), "lock": c["id"], "inputs": {
                "ARTIFACT": {"candidate_id": cand["candidate_id"], **a},
            "CONFIG": {"config_id": c["id"], "signature": c["signature"], "workspace": fz["workspace"],
                       "commandment_path": fz["commandment_path"], "eval_dir": fz["eval_dir"],
                       "oracle_digest": fz["oracle_digest"], "harness_identity": fz["harness_identity"],
                       "timing_basis": fz["timing_basis"], "cases": list(fz["cases"]), "incumbent": c["incumbent"]},
            "INCUMBENT": c["incumbent"], "COMPOSITION": {k: cand[k] for k in ("guards", "default_strategy", "parts")}
            if cand.get("guards") else None,
            "REPLAY_DIR": f"{self.dir}/replay/{cand['candidate_id']}/{c['id']}", "REPEATS": self.repeats}}

    def pass_on(self, cand, c):
        r = self.cell_results.get(self.cell(cand, c))
        return r if r and r["status"] == "pass" else None

    # selection
    def select_all(self):
        served = {}

        def one(c):
            p = self.part_of[c["id"]]
            eps = self.eps(c["id"])
            fallback = "incumbent" if c["incumbent"] else "stock"
            base = {"config_id": c["id"], "partition_id": p["partition_id"], "signature": c["signature"],
                    "epsilon": eps if self.shared(p) else None, "candidate": None}

            def end(status, reason, **extra):
                return {**base, "status": status, "selected": fallback, "reason": reason, **extra}

            if not self.shared(p):
                return end("lane_only", "unresolved contract: " + ", ".join(c["unresolved"]))
            if not self.frozen(c["id"]):
                return end("freeze_failed", obj0(self.frozen_info.get(c["id"])).get("reason") or "never frozen")
            tried = [x for x in self.cands if x["status"] in USABLE and c["id"] in x["eligible"]]
            if not tried:
                return end("no_candidate", "no exported candidate is eligible for this config")
            measured = [(x, self.cell_results[self.cell(x, c)]) for x in tried if self.cell(x, c) in self.cell_results]
            if not measured:
                return end("untested", "no eligible candidate was measured on this config")
            passing = [(x, r) for x, r in measured if r["status"] == "pass"]
            if not passing:
                return end("no_correct_candidate", "every measured candidate failed or was skipped")
            qualified = [(x, r) for x, r in passing if beats(r["speedup_vs_reference"], eps)
                         and r["candidate_ms"] <= r["stock_ms"] * (1 + eps)]
            active = self.active_entries.get(c["id"])
            if active and not c["incumbent"]:
                previous = next(((x, r) for x, r in passing if x["candidate_id"] == active), None)
                if previous and previous[1]["candidate_ms"] <= previous[1]["stock_ms"] * (1 + eps):
                    faster = [(x, r) for x, r in qualified if r["candidate_ms"] < previous[1]["candidate_ms"] * (1 - eps)]
                    qualified = faster or [previous]
                elif self.cell_results.get(f"{active}@{c['id']}", {}).get("status") not in ("pass", "fail_correctness"):
                    return end("retain_incumbent", "previous winner could not be compared")
            ch = choose([{"candidate_id": x["candidate_id"], "speedup": r["speedup"]} for x, r in qualified or passing],
                        eps, lambda i: served.get(i, 0))
            cand = {"candidate_id": ch["pick"]["candidate_id"], "speedup_vs_stock": ch["pick"]["speedup"],
                    "best_candidate_id": ch["best"]["candidate_id"], "best_speedup_vs_stock": ch["best"]["speedup"],
                    "equivalent": ch["equivalent"], "sharing_cost": ch["sharing_cost"]}
            if not qualified:
                if c["incumbent"] is not None:
                    reason = ("the incumbent was not measured on the frozen protocol" if all(r["incumbent_ms"] is None for _, r in passing)
                              else "the candidate did not beat the incumbent within the stock regression limit")
                    regresses = all(r["incumbent_ms"] is not None and r["candidate_ms"] > r["incumbent_ms"] * (1 + eps)
                                    for _, r in passing)
                    return end("retain_incumbent", reason, candidate=cand, material_regression=regresses)
                return end("stock", f"the best candidate does not beat stock by the noise band {eps:.3f}", candidate=cand)
            served[cand["candidate_id"]] = served.get(cand["candidate_id"], 0) + 1
            return {**base, "status": "selected", "selected": cand["candidate_id"], "reason": None, "candidate": cand}

        return {c["id"]: one(c) for c in sorted(self.configs, key=lambda c: c["id"])}

    def gap_lanes(self, sel):
        """Prioritize coverage failures, then recover unexplored strategies within the same budgets."""
        lanes_started = len(self.gen)
        self.gap_log = [{"config_id": r["config_id"], "opened": True, "reason": r.get("lane_reason") or "uncovered after replay"}
                        for r in self.lanes if r.get("role") == "gap_fill" or
                        (r.get("role") == "specialized" and r["config_id"] not in self.specialize)]
        gaps = sorted((c for c in self.configs if self.shared(self.part_of[c["id"]]) and c["id"] not in self.gen
                       and self.frozen(c["id"]) and (sel[c["id"]]["status"] in GAP_STATUSES
                                                     or sel[c["id"]].get("material_regression"))),
                      key=lambda c: (c["priority"] if c["priority"] is not None else math.inf,
                                     -(c["workload_weight"] or 0), c["id"]))
        # A stock win by another group's callable does not test the failed
        # representative's strategy. Retry on a different, frozen member.
        opportunities = [(c, None) for c in gaps]
        queued = {c["id"] for c in gaps}
        exported = {x["origin_config"] for x in self.cands if x["status"] in USABLE or x["status"] == "duplicate"}
        def explore(members, attempted, p, reason):
            available = [self.by_id[i] for i in members if i not in self.gen and self.frozen(i)
                         and sel[i]["status"] == "selected"]
            if not available or members.intersection(queued):
                return
            chosen = min(available, key=lambda c: (
                c["priority"] if c["priority"] is not None else math.inf, -(c["workload_weight"] or 0),
                -min(p["distance"](c["id"], i) for i in attempted), c["id"]))
            opportunities.append((chosen, reason))
            queued.add(chosen["id"])

        for group in self.group_list:
            members = set(group["config_ids"])
            attempted = members.intersection(self.gen)
            if not group["strategy"] or not attempted or members.intersection(exported):
                continue
            p = self.part_by_id[group["partition_id"]]
            explore(members, attempted, p, f"recover unrepresented strategy {group['group_id']}")
        for p in self.parts:
            members = {c["id"] for c in p["configs"]}
            attempted = members.intersection(self.gen)
            distinct = {self.art_key(x, self.replay_build(x)) for x in self.cands
                        if x["partition_id"] == p["partition_id"] and x["status"] in USABLE}
            if len(attempted) >= 2 and len(distinct) == 1:
                explore(members, attempted, p, "representatives yielded only one distinct implementation")
        # A shared win over stock can hide a better shape-specific implementation.
        exact = set()
        for c in sorted(self.configs, key=lambda x: (x["priority"] if x["priority"] is not None else math.inf,
                                                    -(x["workload_weight"] or 0), x["id"])):
            cid = c["id"]
            if cid in queued or cid in self.gen or sel[cid]["status"] != "selected":
                continue
            p = self.part_of[cid]
            important = c["priority"] is not None or (
                p["selection"]["weighted"] and c["workload_weight"] == max(x["workload_weight"] or 0 for x in p["configs"]))
            if not important:
                continue
            tested = [x for x in self.cands if self.pass_on(x, c)]
            unexplored = any(g["strategy"] and not set(g["config_ids"]).intersection(self.gen)
                             for g in self.group_of[cid])
            if len(tested) == 1 or unexplored:
                exact.add(cid)
                opportunities.append((c, "independent search for a priority config with limited strategy coverage"))
        batch, reserved = [], 0
        for c, reason in opportunities:
            if lanes_started + len(batch) >= self.max_lanes:
                self.gap_log.append({"config_id": c["id"], "opened": False, "reason": "max_lanes exhausted"})
                continue
            if len(batch) >= (self.state.get("gpu_count") or 1):
                break
            specialized = c["id"] in exact
            need = 1 if specialized else sum(1 for x in self.part_of[c["id"]]["configs"] if self.frozen(x["id"]))
            if self.replay_used + reserved + need > self.replay_budget:
                self.gap_log.append({"config_id": c["id"], "opened": False,
                                     "reason": f"replay_budget cannot cover {need} replay job(s)"})
                continue
            reserved += need
            action = self.lane_action(c, "specialized" if specialized else "gap_fill")
            if reason:
                action["reason"] = reason
                existing = self.cand_by_id[sel[c["id"]]["selected"]]
                action["args"]["task"] += (
                    f"\nReason for this lane: {reason}. The current shared winner is "
                    f"{existing['artifact']['file']} ({self.pass_on(existing, c)['candidate_ms']:.6g} ms here). "
                    "Use it as a comparator. Implement and measure a distinct strategy on this frozen workload.")
            batch.append(action)
        return batch

    def compositions(self, sel):
        """Guarded composition: candidates that win different cases of one config, behind runtime guards.

        Records the compositions already answered and returns new compose jobs; the caller runs those only
        once no replay or gap lane is left, and each one reserves the replay its result needs."""
        actions, self.composition_log, self.pending_compositions = [], [], []
        for c in self.configs:
            if sel[c["id"]]["status"] not in ("selected", "retain_incumbent", "stock"):
                continue
            eps = self.eps(c["id"])
            passing = [(x, self.pass_on(x, c)) for x in self.cands if x["status"] in USABLE and not x.get("guards")
                       and c["id"] in x["eligible"] and self.pass_on(x, c)]
            wins = complementary_wins({x["candidate_id"]: {pc["case_id"]: pc["candidate_ms"] for pc in r["per_case"]}
                                       for x, r in passing}, eps)
            strategies = sorted(wins)
            if len(strategies) < 2:
                continue
            log = {"config_id": c["id"], "strategies": strategies}
            key = f"compose:{c['id']}"
            if key not in self.results:
                if self.replay_used + len(actions) >= self.replay_budget:
                    self.composition_log.append({**log, "status": "skipped", "reason": "replay_budget exhausted"})
                    continue
                fz = self.frozen_info[c["id"]]
                actions.append({"type": "compose", "id": c["id"], "lock": None, "inputs": {
                    "ADAPTER": self.part_of[c["id"]]["adapter"], "SIGNATURE_AXES": self.axes,
                    "CONFIG": {"config_id": c["id"], "signature": c["signature"], "workspace": fz["workspace"],
                               "commandment_path": fz["commandment_path"]},
                    "STRATEGIES": [{"candidate_id": s, "file": self.cand_by_id[s]["artifact"]["file"],
                                    "entrypoint": self.cand_by_id[s]["artifact"]["entrypoint"],
                                    "source_digest": self.cand_by_id[s]["artifact"]["source_digest"], "wins": wins[s]}
                                   for s in strategies],
                    "SOURCE_PATH": self.cand_by_id[strategies[0]]["artifact"]["source_path"],
                    "ARTIFACT_DIR": f"{self.dir}/artifacts/{c['id']}.composed"}})
                continue
            R = obj0(self.results[key])
            d = f"{self.dir}/artifacts/{c['id']}.composed"
            a = obj0(R.get("artifact"))
            raw_guards = R.get("guards")
            guards = [g for g in raw_guards if is_obj(g) and text(g.get("condition")) and g.get("strategy") in strategies] if isinstance(raw_guards, list) else []
            why = (clip(R.get("reason"), 400) or "composer returned no artifact") if R.get("composed") is not True \
                else self.artifact_error(a, d) or ("composition has no valid runtime guard" if not guards or len(guards) != len(raw_guards) else
                                                   "composition has no valid default strategy"
                                                   if R.get("default_strategy") not in strategies else None)
            if why:
                self.composition_log.append({**log, "status": "compose_failed", "reason": why})
                continue
            p = self.part_of[c["id"]]
            comp = {"candidate_id": f"{c['id']}.composed", "partition_id": p["partition_id"], "origin": "composition",
                    "origin_config": c["id"], "status": "composed", "eligible": [c["id"]], "preconditions": [],
                    "artifact": self.artifact_of(a, p), "guards": guards, "default_strategy": R["default_strategy"],
                    "parts": strategies, "only_signature": c["signature"], "reason": None}
            self.cands.append(comp)
            self.cand_by_id[comp["candidate_id"]] = comp
            best_single = max(r["speedup"] for x, r in passing)
            log.update(candidate_id=comp["candidate_id"], best_single_speedup=best_single)
            self.composition_log.append(log)
            self.pending_compositions.append((comp, c, eps, best_single, log))
        return actions

    def settle_compositions(self):
        for comp, c, eps, best_single, log in self.pending_compositions:
            r = self.pass_on(comp, c)
            if self.cell(comp, c) not in self.cell_results and not any(u["config_id"] == c["id"] and u["candidate_id"] ==
                                                                       comp["candidate_id"] for u in self.untested):
                log.update(status="pending", reason=None)
                continue
            if r and beats(r["speedup"] / best_single, eps):
                log.update(status="composed", reason=None, speedup_vs_stock=r["speedup"])
            else:
                comp.update(status="compose_rejected", eligible=[],
                            reason="does not beat the best single strategy by the noise band" if r else "did not pass replay")
                log.update(status="compose_rejected", reason=comp["reason"], speedup_vs_stock=r["speedup"] if r else None)

    # one round
    def step(self):
        self.groups()
        if "plan:plan" not in self.results:
            return [self.plan_action()]
        lanes = []
        started = {r["config_id"] for r in self.lanes}
        for c in self.configs:
            cid = c["id"]
            if cid in started:
                continue
            role = "representative" if cid in self.reps else "freeze"
            lanes.append(self.lane_action(c, "specialized" if cid in self.specialize else role))
        if lanes:
            return lanes
        self.judge_lanes()
        self.build_candidates()
        if self.exports:
            return self.exports
        replays = self.schedule_replays()
        if replays:
            return replays
        compose = self.compositions(self.select_all())
        replays += self.schedule_composition_replays()
        actions = replays or self.gap_lanes(self.select_all()) or compose
        if actions:
            return actions
        self.settle_compositions()
        self.selections = self.select_all()
        self.gap_lanes(self.selections)
        return self.recover_incumbents(self.selections)

    def schedule_composition_replays(self):
        todo = []
        for comp, c, *_ in self.pending_compositions:
            key = self.cell(comp, c)
            if f"replay:{key}" in self.results:
                self.cell_results[key] = self.judge_replay(comp, c, self.results[f"replay:{key}"], from_file=True)
            elif self.replay_used + len(todo) < self.replay_budget:
                todo.append(self.replay_action(comp, c))
            else:
                self.untested.append({"candidate_id": comp["candidate_id"], "config_id": c["id"], "reason": "replay_budget exhausted"})
        return todo

    # the final files
    def finalize(self, out_dir):
        sel = self.selections
        rows = []
        for x in self.cands:
            for c in self.configs:
                r = self.cell_results.get(self.cell(x, c))
                if not r:
                    continue
                frozen = self.frozen_info.get(c["id"], {})
                tol = frozen.get("tolerance", {})
                times = {pc["case_id"]: pc for pc in r.get("per_case") or []}
                for case_id in frozen.get("cases") or [None]:
                    pc = times.get(case_id) or {}
                    stock = (frozen.get("cases") or {}).get(case_id) or {}
                    rows.append({"candidate_id": x["candidate_id"], "artifact": x["artifact"], "config_id": c["id"],
                                 "case_id": case_id, **{k: r.get(k) for k in ("status", "reason", "reused", "verified_by")},
                                 "speedup_vs_stock": r.get("speedup"), "per_case": [pc] if pc else [],
                                 "latency": {"median_ms": pc.get("candidate_ms"), "repeats": pc.get("repeats"),
                                             "cv": pc.get("candidate_cv")} if pc else None,
                                 "reference": {"kind": r.get("reference"), "stock_ms": stock.get("stock_ms"),
                                               "stock_repeats_ms": stock.get("stock_repeats_ms"),
                                               "incumbent_ms": pc.get("incumbent_ms"), "incumbent_reason": r.get("incumbent_reason"),
                                               **tol},
                                 "harness": frozen.get("harness_identity"), "oracle_digest": frozen.get("oracle_digest"),
                                 "timing_basis": frozen.get("timing_basis"), "epsilon": tol.get("epsilon"),
                                 "repeats": pc.get("repeats"), "gfx": frozen.get("gfx")})
        revision = self.prior["revision"] + 1 if self.prior else 1
        if self.registry:
            revision = self.registry.revision
        inventory = [{"config_id": c["id"], "signature": c["signature"], "signature_ranges": c["signature_ranges"],
                      "contract": self.contract_of(c),
                      "partition_id": self.part_of[c["id"]]["partition_id"]} for c in self.configs]
        inv_key = lambda x: canon({"signature": x.get("signature"), "contract": x.get("contract")})
        prior_inv = [x for x in (self.prior or {}).get("inventory") or [] if is_obj(x)]
        inventory_diff = {
            "prior_revision": self.prior["revision"],
            "added": [x["config_id"] for x in inventory if not any(inv_key(y) == inv_key(x) for y in prior_inv)],
            "removed": [y.get("config_id") or canon(y.get("signature")) for y in prior_inv
                        if not any(inv_key(x) == inv_key(y) for x in inventory)],
        } if self.prior else None
        chosen, fallback_checks = [], []
        arts, art_id, manifest_errors = [], {}, []
        for c in self.configs:
            s = sel[c["id"]]
            if s["status"] == "selected":
                chosen.append(s)
            elif s.get("retained_candidate"):
                chosen.append({**s, "selected": s["retained_candidate"]})
            elif self.registry:
                old = any(e.get("family_id") == self.family_id and e.get("signature") == c["signature"]
                          and e.get("contract") == self.contract_of(c) for e in (self.prior or {}).get("entries", []))
                inc = c["incumbent"] or {}
                fb = self.fallback or {}
                if fb.get("callable") and self.frozen(c["id"]) and supports(fb.get("contract") or {}, self.contract_of(c)):
                    check = {"family_id": self.family_id, "config_id": c["id"], "contract": self.contract_of(c),
                             "signature": c["signature"], "target": self.frozen_info[c["id"]]["gfx"]}
                    if inc:
                        if not HEX64.fullmatch(str(inc.get("source_digest"))) or not text(inc.get("entrypoint")):
                            manifest_errors.append(f"{c['id']}: missing incumbent identity for fallback verification")
                        check.update(source_digest=inc.get("source_digest"), entrypoint=inc.get("entrypoint"))
                    fallback_checks.append(check)
                elif inc or old:
                    manifest_errors.append(f"{c['id']}: cannot verify a route for the previously deployed implementation")
        for s in chosen:
            x = self.cand_by_id[s["selected"]]
            if self.art_key(x) in art_id:
                continue
            art_id[self.art_key(x)] = f"a{len(arts) + 1}"
            a = x["artifact"]
            # Store immutable bytes with this snapshot even if the winner came from a prior run.
            # The old manifest stays usable if the candidate changes during packaging.
            rel = Path("published") / a["source_digest"] / Path(a["file"]).name
            path = Path(out_dir) / rel
            try:
                store_package(a["file"], path, a["source_digest"])
            except (ValueError, OSError) as exc:
                manifest_errors.append(f"cannot package {x['candidate_id']}: {exc}")
            arts.append({"artifact_id": art_id[self.art_key(x)], "candidate_id": x["candidate_id"],
                         "path": rel.as_posix(), "abs_path": path.resolve().as_posix(),
                         "source_path": a["source_path"], "entrypoint": a["entrypoint"],
                         "source_digest": a["source_digest"], "build_identity": a["build_identity"], "adapter": a["adapter"],
                         "language": a["language"], "preconditions": x["preconditions"],
                         "task": self.part_by_id[x["partition_id"]]["contract"]["task"],
                         "mode": self.part_by_id[x["partition_id"]]["contract"]["mode"],
                         **{k: x[k] for k in ("only_signature", "guards", "default_strategy", "parts") if k in x}})
        entries = []
        for s in chosen:
            c, x = self.by_id[s["config_id"]], self.cand_by_id[s["selected"]]
            r = self.cell_results[self.cell(x, c)]
            entries.append({"family_id": self.family_id, "target": self.frozen_info[c["id"]]["gfx"], "contract": self.contract_of(c),
                            "signature": c["signature"], "artifact_id": art_id[self.art_key(x)], "config_id": c["id"],
                            "evidence": {**self.evidence(x, c, r), "candidate_id": x["candidate_id"],
                                         "speedup_vs_stock": r["speedup"], "epsilon": s["epsilon"],
                                         "verified_by": r.get("verified_by")}})
        fb = self.fallback or {}
        targets = sorted({f["gfx"] for f in self.frozen_info.values() if f.get("gfx")} or ({self.gfx} if self.gfx else set()))
        manifest = {
            "schema_version": 1, "workload_id": self.workload_id, "revision": revision,
            "families": [{"family_id": self.family_id, "operator": self.operator,
                          "target": {"gfx": targets[0] if len(targets) == 1 else None, "target": self.target or None},
                          "targets": targets, "signature_axes": self.axes,
                          "partitions": [{"partition_id": p["partition_id"], "contract": p["contract"]} for p in self.parts]}],
            "artifacts": arts, "entries": entries, "inventory": inventory,
            "fallback_checks": fallback_checks,
            "fallback": {"family_id": self.family_id, "targets": targets,
                         "callable": text(fb.get("callable")), "contract": fb.get("contract") if is_obj(fb.get("contract")) else None},
        }
        keys = [canon([e["target"], e["contract"], e["signature"]]) for e in entries]
        manifest_errors.extend(f"entry {e['config_id']}: duplicate dispatch key" for i, e in enumerate(entries) if keys.index(keys[i]) != i)
        records = [{"config_id": c["id"], "partition_id": self.part_of[c["id"]]["partition_id"],
                    "group_id": self.group_of[c["id"]][0]["group_id"], "group_ids": [g["group_id"] for g in self.group_of[c["id"]]],
                    "role": self.gen[c["id"]]["role"] if c["id"] in self.gen else "sibling",
                    **{k: c[k] for k in ("mode", "target_language", "kernel_path", "signature", "contract", "incumbent",
                                         "signature_ranges", "unresolved", "workload_weight", "weight_source", "priority")},
                    "lane": {k: v for k, v in self.gen[c["id"]].items() if k != "per_case_candidates"} if c["id"] in self.gen else None,
                    "freeze": self.frozen_info.get(c["id"]), "selection": sel[c["id"]]} for c in self.configs]
        by_status = {}
        for s in sel.values():
            by_status[s["status"]] = by_status.get(s["status"], 0) + 1
        summary = {"total": len(self.configs), "selected": by_status.get("selected", 0), "by_status": by_status,
                   "candidates": len(self.cands), "lanes_started": len(self.gen), "max_lanes": self.max_lanes,
                   "replay_jobs": self.replay_used, "replay_budget": self.replay_budget, "untested_cells": len(self.untested),
                   "specialized_lanes": sum(x["role"] == "specialized" for x in self.gen.values()),
                   "registry_hits": sum(r.get("reused") == "registry" for r in self.cell_results.values()),
                   "manifest_entries": 0 if manifest_errors else len(entries), "manifest_revision": revision}
        selection = {"schema_version": 1, "family_id": self.family_id, "operator": self.operator,
                     "candidates": [{k: v for k, v in x.items() if k != "source"} |
                                    {"source": {k: x["source"][k] for k in ("patch", "round", "base_commit")} if x.get("source") else None}
                                    for x in self.cands],
                     "rows": rows, "untested": self.untested, "selections": [sel[c["id"]] for c in self.configs],
                     "compositions": self.composition_log, "gap_filling": self.gap_log}
        results = {"schema_version": 1, "family_id": self.family_id, "operator": self.operator, "description": self.description,
                   "eval_dir": self.dir, "summary": summary, "configs": records, "inventory_diff": inventory_diff,
                   "workload_id": self.workload_id, "import_errors": self.import_errors, "manifest_errors": manifest_errors}
        paths = {k: f"{self.dir}/{name}" for k, name in (
            ("plan_path", "family_plan.json"), ("selection_path", "family_selection.json"),
            ("results_path", "family_results.json"), ("report_path", "family_report.md"))}
        out = Path(out_dir)
        if self.registry:
            paths["strategy_registry_dir"] = self.registry.root.as_posix()
            try:
                self.registry.merge(self.observations(revision))
                if not manifest_errors:
                    paths["active_manifest_path"] = self.registry.publish(manifest).as_posix()
            except (OSError, ValueError, sqlite3.Error) as exc:
                manifest_errors.append(str(exc))
                summary["manifest_entries"] = 0
        write_json(out / "family_selection.json", selection)
        write_json(out / "family_results.json", results)
        if not manifest_errors:
            write_json(out / "dispatch_manifest.json", manifest)
        (out / "family_report.md").write_text(self.report(summary, sel, rows), encoding="utf-8")
        return {**paths, "manifest_path": None if manifest_errors else f"{self.dir}/dispatch_manifest.json",
                "summary": summary, "manifest_errors": manifest_errors,
                "validation_status": "invalid_manifest" if manifest_errors else "ok" if entries else "no_selected_config"}

    def report(self, summary, sel, rows):
        fmt = lambda v: "n/a" if v is None else f"{v:.3f}x" if isinstance(v, float) else str(v)
        lines = [f"# Operator family report: {self.family_id}", "",
                 f"{summary['selected']}/{summary['total']} config(s) selected a GEAK callable; "
                 f"{summary['lanes_started']} lane(s), {summary['replay_jobs']} replay job(s) of {summary['replay_budget']}, "
                 f"{summary['untested_cells']} untested cell(s).", "",
                 "## Partitions", "", "| partition | configs | shared | representatives |", "|---|---|---|---|"]
        for p in self.parts:
            lines.append(f"| {p['partition_id']} | {', '.join(c['id'] for c in p['configs'])} | {self.shared(p)} | "
                         f"{', '.join(p['selection']['selected'])} |")
        lines += ["", "## Selection", "", "| config | status | selected | speedup vs stock | reason |", "|---|---|---|---|---|"]
        for c in self.configs:
            s = sel[c["id"]]
            lines.append(f"| {c['id']} | {s['status']} | {s['selected']} | "
                         f"{fmt((s['candidate'] or {}).get('speedup_vs_stock'))} | {s['reason'] or ''} |")
        lines += ["", "## Replay matrix", "", "| candidate | config | case | status | median ms | repeats |",
                  "|---|---|---|---|---:|---:|"]
        for r in rows:
            latency = r.get("latency") or {}
            lines.append(f"| {r['candidate_id']} | {r['config_id']} | {r.get('case_id') or '—'} | {r['status']} | "
                         f"{latency.get('median_ms', '—')} | {latency.get('repeats', '—')} |")
        return "\n".join(lines) + "\n"


def write_json(path, data):
    write_bytes_atomic(path, (json.dumps(data, indent=2) + "\n").encode())


def prepare_task(state, out):
    discovered = state.get("discovered")
    try:
        spec, inferred = prepare(state["prepare"], discovered, LANE_FIELDS)
        if obj0(spec.get("inventory")).get("path") is not None:
            rows, source = inventory_records(spec, obj0(spec.get("deployment")).get("signature_axes"))
            spec = {**spec, "inventory": {**source, "records": rows}}
        ctx, errors = validate({"spec": spec})
        if errors:
            raise ValueError(", ".join(errors))
        missing = sorted({k for c in ctx["configs"] for k in c["unresolved"]})
        if missing and discovered is None and inferred:
            raise NeedDiscovery("check missing contract fields: " + ", ".join(missing))
    except NeedDiscovery as exc:
        if discovered is not None:
            raise ValueError(f"{exc}. Provide concrete cases or an explicit family_spec") from exc
        return {"actions": [], "discovery": {"reason": str(exc)}}
    write_json(out / "family_spec.json", spec)
    return {"actions": [], "prepared": {"family_id": ctx["family_id"], "workload_id": ctx["workload_id"],
                                        "target": spec.get("target"), "defaults": spec.get("defaults"),
                                        "digest": digest(spec)}}


def step(state, out_dir=None):
    out = Path(out_dir or state["family_dir"])
    try:
        if "prepare" in state:
            return prepare_task(state, out)
        if "prepared_digest" in state:
            spec = json.loads((out / "family_spec.json").read_text(encoding="utf-8"))
            if digest(spec) != state["prepared_digest"]:
                raise ValueError("prepared family_spec.json changed during the run")
            state = {**state, "spec": spec}
        if state.get("strategy_registry_dir") == "default":
            state = {**state, "strategy_registry_dir": default_registry_dir()}
    except (OSError, TypeError, ValueError) as exc:
        return {"errors": [f"family preparation: {exc}"], "actions": []}
    ctx, errors = validate(state)
    if errors:
        return {"errors": errors, "actions": []}
    if state.get("strategy_registry_dir"):
        try:
            registry = StrategyRegistry(state["strategy_registry_dir"], ctx["workload_id"], ctx["family_id"])
            ctx["registry"] = registry
            ctx["prior"] = registry.pin(out, ctx["prior"])
        except (ValueError, OSError, sqlite3.Error) as exc:
            return {"errors": [f"strategy registry: {exc}"], "actions": []}
    fam = Family(state, ctx)
    errors = fam.errors()
    if errors:
        return {"errors": errors, "actions": []}
    actions = fam.step()
    if "plan:plan" in fam.results:
        write_json(out / "family_plan.json", fam.plan())
    if actions:
        reply = {"errors": [], "actions": actions}
        if fam.registry:
            reply["strategy_registry_dir"] = fam.registry.root.as_posix()
        return reply
    return {"errors": [], "actions": [], "final": fam.finalize(out)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("step")
    s.add_argument("--state", type=Path, required=True)
    s.add_argument("--out-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        state = json.loads(args.state.read_text(encoding="utf-8"))
        print(json.dumps(step(state, args.out_dir)))
    except (OSError, ValueError) as error:
        print(json.dumps({"errors": [f"family_search failed: {error}"], "actions": []}))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
