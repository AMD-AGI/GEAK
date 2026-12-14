# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read a single GEAK task into the ordinary family inventory, without importing task code."""

import hashlib
import json
import re
from pathlib import Path


class NeedDiscovery(ValueError):
    """Task source or test code must supply information absent from the case table."""


def read_json(path):
    data = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in data.splitlines() if line.strip()]
    return json.loads(data)


def mapping(value, name):
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be an object")
    return value


def task_table(root, request, meta, op):
    path = request.get("workload_spec_path") or op.get("workload_path")
    if path:
        path = root / path
        return read_json(path), path.as_posix()
    if "workload" in op or "workload" in meta:
        return op.get("workload", meta.get("workload")), "op_spec.workload" if "workload" in op else "meta.json:workload"
    for name in ("workload.json", "cases.json", "cases.jsonl", "invocations.jsonl"):
        if (root / name).is_file():
            return read_json(root / name), (root / name).as_posix()
    for obj, source in ((op, "op_spec"), (meta, "meta.json")):
        if any(k in obj for k in ("configs", "records", "cases", "invocations", "shapes", "signature")):
            return obj, source
    return None, None


def rows_from(table):
    if isinstance(table, list):
        return table
    for key in ("configs", "records", "cases", "invocations"):
        if key in table:
            return table[key]
    shapes = table.get("shapes", table.get("signature"))
    if shapes is None:
        raise ValueError("workload needs a single operator's cases, records, invocations or shapes")
    if isinstance(shapes, list) and shapes and isinstance(shapes[0], (dict, list)):
        return [{"signature": shape} for shape in shapes]
    return [{"signature": shapes}]


def named_signature(row, axes, operator):
    shape = row.get("signature", row.get("shape", row.get("shapes")))
    if shape is None:
        if not axes and operator.lower() == "gemm" and all(k in row for k in ("M", "N", "K")):
            axes = ["M", "N", "K"]
        if axes and all(k in row for k in axes):
            shape = {k: row[k] for k in axes}
    if isinstance(shape, dict) and shape:
        if not axes:
            axes = ["M", "N", "K"] if set(shape) == {"M", "N", "K"} else sorted(shape)
        if set(axes) != set(shape):
            raise ValueError("inconsistent named signature axes across task cases")
        shape = [shape[k] for k in axes]
    if not axes or not isinstance(shape, list):
        raise NeedDiscovery("identify the named runtime axes and exact signature for each case")
    return axes, shape


def prepare(request, discovered, lane_fields):
    """Return the family and whether its contract can be supplemented from task source."""
    root = Path(request.get("kernel_path") or "")
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("kernel_path must be an existing absolute task directory")
    root = root.resolve()
    if (root / "family_spec.json").is_file():
        return mapping(read_json(root / "family_spec.json"), "family_spec.json"), False
    meta = mapping(read_json(root / "meta.json"), "meta.json") if (root / "meta.json").is_file() else {}
    if "family_spec" in meta:
        return mapping(meta["family_spec"], "meta.family_spec"), False
    op = {**mapping(meta.get("op_spec", {}), "meta.op_spec"), **mapping(request.get("op_spec", {}), "op_spec")}
    table, source = task_table(root, request, meta, op)
    info = {} if table is None or isinstance(table, list) else mapping(table, "workload")
    found = mapping(discovered, "discovery") if discovered is not None else {}
    if discovered is not None and not (isinstance(found.get("source"), str) and found["source"].strip()):
        raise ValueError("discovery must identify the source of the task cases or contract")
    details = {k: v for k, v in {**meta, **info, **op}.items() if v is not None}
    operator = details.get("operator") or details.get("op_kind") or found.get("operator")
    language = (request.get("target_language") or details.get("target_language") or details.get("backend")
                or found.get("target_language"))
    if not isinstance(operator, str) or not isinstance(language, str):
        raise NeedDiscovery("identify the operator and implementation language")
    if table is None:
        rows, source = found.get("cases"), found.get("source")
        if not rows:
            raise NeedDiscovery("no concrete case table in task metadata")
    else:
        rows = rows_from(table)
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a non-empty task case table")
    deployment = mapping(details.get("deployment", {}), "deployment").copy()
    axes = deployment.get("signature_axes") or details.get("signature_axes") or found.get("signature_axes")
    if axes is not None and (not isinstance(axes, list) or not all(isinstance(a, str) for a in axes)):
        raise ValueError("signature_axes must be a list of names")
    if "categorical_axes" in details:
        deployment["categorical_axes"] = details["categorical_axes"]
    supplements = found.get("cases") if table is not None else None
    if supplements and (not isinstance(supplements, list) or len(supplements) != len(rows)):
        raise ValueError("discovery must cover every original case in order")
    # Inferred fields can fill gaps only. The task and caller retain control over the ABI and inputs.
    fields = ("op_kind", "abi", "target_callable", "inputs", "dtype", "input_dtypes", "output_dtype",
              "layout", "quantization", "state_updates", "graph", "cuda_graph_safe", "semantics", "math_contract")
    extra = mapping(found.get("op_spec", {}), "discovered op_spec")
    base_contract = mapping(details.get("contract", {}), "contract")
    common = {k: extra[k] for k in fields if k in extra and k not in details and k not in base_contract}
    if isinstance(details.get("cuda_graph_safe"), bool):
        common.pop("graph", None)
    if details.get("target_callable"):
        common.pop("abi", None)
    common.update({k: details[k] for k in fields if k in details})
    common.update({k: v for k, v in op.items() if v is not None and k not in ("workload", "workload_path", "cases", "shapes")})
    common.setdefault("op_kind", operator)
    grouped = {}
    configs = "configs" in info or "records" in info
    for index, raw in enumerate(rows):
        row = {"signature": raw} if isinstance(raw, list) else mapping(raw, "case")
        supplement = mapping(supplements[index], "discovered case") if supplements else {}
        if supplement:
            for k in ("case_id", "name", "sig"):
                if row.get(k) and supplement.get("case_id") and row[k] != supplement["case_id"]:
                    raise ValueError("discovery cannot change case IDs or order")
        try:
            axes, sig = named_signature(row, axes, operator)
        except NeedDiscovery:
            if not supplement:
                raise
            axes, sig = named_signature(supplement, axes, operator)
        desc = {**common, **{k: row[k] for k in fields if k in row}, **mapping(row.get("op_spec", {}), "case.op_spec")}
        if row.get("dtypes"):
            desc["input_dtypes"] = row["dtypes"]
        desc["shapes"] = dict(zip(axes, sig))
        contract = {**base_contract, **mapping(row.get("contract", {}), "case.contract")}
        semantics = {k: row.get(k, details.get(k)) for k in ("math_contract", "transpose_b", "bias", "regime")
                     if k in row or k in details}
        if semantics:
            contract["semantics"] = {**semantics, **mapping(contract.get("semantics", desc.get("semantics", {})), "semantics")}
        config = {"signature": sig, "op_spec": desc, "contract": contract}
        for k in ("priority", "overrides", "signature_ranges", "incumbent", "workload_weight", "weight_source", "cases"):
            if k in row:
                config[k] = row[k]
        if configs and "id" in row:
            config["id"] = row["id"]
        name = row.get("case_id") or row.get("name") or row.get("sig")
        if not name and not configs:
            name = row.get("id")
        key = json.dumps(config, sort_keys=True)
        if name and "cases" not in config:
            if key in grouped and "cases" not in grouped[key]:
                raise ValueError("cannot mix named and unnamed cases for the same configuration")
            group = grouped.setdefault(key, config)
            group.setdefault("cases", []).append({**row, "case_id": name})
        elif key in grouped:
            raise ValueError("duplicate unnamed configuration in task cases")
        else:
            grouped[key] = config
    for config in grouped.values():
        cases = config.get("cases")
        if not isinstance(cases, list) or not cases or "workload_weight" in config:
            continue
        for metric in ("weight", "count"):
            if all(isinstance(c, dict) and c.get(metric) is not None for c in cases):
                values = [c[metric] for c in cases]
                if any(type(v) not in (int, float) or v < 0 for v in values):
                    raise ValueError(f"invalid case {metric}")
                config.update(workload_weight=sum(values), weight_source=f"{source}:{metric}")
                break
    deployment["signature_axes"] = axes
    family = re.sub(r"[^A-Za-z0-9._-]", "_", operator).strip("._-")[:100]
    identity = json.dumps([root.as_posix(), request.get("workload_spec_path") or op.get("workload_path")])
    workload = "task-" + hashlib.sha256(identity.encode()).hexdigest()[:24]
    spec = {"operator": operator, "family_id": details.get("family_id", family),
            "workload_id": details.get("workload_id", workload), "deployment": deployment,
            "defaults": {"target_language": language, **{k: request[k] for k in lane_fields if k in request}},
            "inventory": {"source": source, "scope": root.as_posix(), "config": {"kernel_path": root.as_posix()},
                          "records": list(grouped.values())}}
    if discovered is not None:
        spec["discovery_source"] = found["source"]
    for k in ("family_id", "workload_id", "specialize_configs", "initial_lanes", "max_lanes", "replay_budget"):
        if k in request:
            spec[k] = request[k]
    for k in ("fallback", "target"):
        if isinstance(details.get(k), dict):
            spec[k] = details[k]
    return spec, True
