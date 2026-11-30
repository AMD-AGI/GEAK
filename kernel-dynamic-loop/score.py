# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare full native UT receipts using a caller-supplied fixed case metric."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def load_receipt(path, weights, required):
    content = path.read_bytes()
    result = json.loads(content)
    gates = result["gates"]
    if (
        result["ok"] is not True or result["verdict"] != "pass" or result["exit_code"] != 0
        or result.get("reused_gates") or set(gates) != required
        or any(gate["ok"] is not True for gate in gates.values())
        or result.get("validation_mode", "performance") != "performance"
        or result.get("performance_measured", True) is not True
        or gates["timing"].get("status", "pass") != "pass"
    ):
        raise ValueError(f"{path}: expected a complete native pass with fresh gates")

    rows = gates["timing"]["per_case"]
    times = {row["sig"]: row["optimized_ms"] for row in rows}
    if len(times) != len(rows) or times.keys() != weights.keys():
        raise ValueError(f"{path}: the timed cases differ from the frozen policy")
    if not all(type(t) in (float, int) and math.isfinite(t) and t > 0 for t in times.values()):
        raise ValueError(f"{path}: expected positive finite case times")

    identity = (result["target_callable"], result["contract_sha256"])
    snapshot = result["snapshot_sha256"]
    if not all(isinstance(value, str) and value for value in (*identity, snapshot)):
        raise ValueError(f"{path}: missing native task or snapshot identity")
    cost = math.fsum(weights[sig] * t for sig, t in times.items())
    if not math.isfinite(cost) or cost <= 0:
        raise ValueError(f"{path}: invalid weighted time")
    return identity, {
        "path": str(path), "sha256": hashlib.sha256(content).hexdigest(),
        "snapshot": snapshot, "cost": cost,
    }


def compare(policy, originals, candidates):
    weights = policy["coefficients"]
    required = set(policy["required_gates"])
    if (
        "timing" not in required or not isinstance(weights, dict) or not weights
        or not all(type(w) in (float, int) and math.isfinite(w) and w >= 0 for w in weights.values())
        or not any(weights.values())
    ):
        raise ValueError("Expected nonnegative finite case weights and a required timing gate")
    if "required_cases" in policy and set(policy["required_cases"]) != weights.keys():
        raise ValueError("The policy's required cases differ from its coefficients")
    if not originals or len(originals) != len(candidates):
        raise ValueError("Supply the same positive number of original and candidate runs")

    seen = set()
    tasks = set()
    groups = {}
    for label, paths in (("original", originals), ("candidate", candidates)):
        records = []
        for path in paths:
            task, record = load_receipt(path, weights, required)
            tasks.add(task)
            if record["sha256"] in seen:
                raise ValueError(f"{path}: duplicate native receipt")
            seen.add(record["sha256"])
            records.append(record)
        if len({r["snapshot"] for r in records}) != 1:
            raise ValueError(f"{label} runs have different native snapshots")
        groups[label] = records
    if len(tasks) != 1:
        raise ValueError("Runs have different native tasks or contracts")
    original_cost = math.fsum(r["cost"] for r in groups["original"])
    candidate_cost = math.fsum(r["cost"] for r in groups["candidate"])
    ratio = original_cost / candidate_cost
    if not math.isfinite(ratio):
        raise ValueError("Invalid ratio of weighted times")
    same_source = groups["original"][0]["snapshot"] == groups["candidate"][0]["snapshot"]
    return {"speedup": 1.0 if same_source else ratio, "measured_ratio": ratio, **groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--original", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    try:
        result = compare(json.loads(args.policy.read_bytes()), args.original, args.candidate)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
