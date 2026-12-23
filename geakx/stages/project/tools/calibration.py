#!/usr/bin/env python3
"""Calibrate InferaSim's kernel times to a measured profile of the same deployment.

    python3 calibration.py --kernels kernels.json --sim-report sim_kernels.json \
        --opmap opmap.json --measured-tokens N --sim-tokens M \
        [--decode-gap-us X --mixed-gap-us Y] [--pool-gap POOL=DECODE_US:MIXED_US] \
        --out calibration.json

The op map's `calibration` list names, for each simulator operation, the profile kernels
that implement it (optionally one phase):
  [{"op": "moe_gate_up", "pool": "engine", "kernels": ["<kernels.json id>", ...],
    "phase": "decode", "dims": {...}, "ranges": {...}}, ...]

  factor   (profiled ms / measured output tokens) / (simulated ms / simulated output tokens),
           per entry; the simulated ms sums the sim report's rows the entry matches
  extras   the profile's device time no entry claims (denominator total minus claimed),
           charged as a share of the claimed time
  steps    the measured per-step gap between kernels (wall minus device per step); InferaSim
           charges it on every decode-only / prefill-carrying step when given
Tokens normalise the two runs to the same work: pass the output tokens the profile's
device total was accumulated over and those of the simulated run (score.py reports them).
Stdlib only.
"""
import argparse
import json


def read(path):
    with open(path) as f:
        return json.load(f)


def matches(row, entry):
    if row.get("op") != entry["op"]:
        return False
    if entry.get("pool") is not None and row.get("pool") != entry["pool"]:
        return False
    if any(row.get(d) != v for d, v in (entry.get("dims") or {}).items()):
        return False
    return all(row.get(d) is not None and lo <= row[d] <= hi
               for d, (lo, hi) in (entry.get("ranges") or {}).items())


def profiled_ms(kernels_doc, ids, phase):
    found = {k["id"]: k for k in kernels_doc.get("kernels", [])}
    missing = [i for i in ids if i not in found]
    if missing:
        raise SystemExit("kernels.json has no kernel %s" % ", ".join(missing))
    return sum((p.get("instances") or 0) * (p.get("us_per_instance") or 0) / 1000.0
               for i in ids for p in found[i].get("points", [])
               if phase is None or p["phase"].lower() == phase.lower())


def build(kernels_doc, sim, opmap, measured_tokens, sim_tokens, gaps):
    rows = sim.get("kernels") or []
    claimed, factors, table = set(), [], []
    for e in opmap.get("calibration") or []:
        phase = e.get("phase")
        for k in e["kernels"]:
            for ph in ([phase.lower()] if phase else ["decode", "prefill"]):
                if (k, ph) in claimed:
                    raise SystemExit("kernel %s (%s) is claimed by two calibration entries" % (k, ph))
                claimed.add((k, ph))
        meas = profiled_ms(kernels_doc, e["kernels"], phase)
        simulated = sum(r.get("est_total_ms") or 0.0 for r in rows if matches(r, e))
        if simulated <= 0:
            raise SystemExit("the sim report has no time for %s/%s" % (e.get("pool"), e["op"]))
        f = (meas / measured_tokens) / (simulated / sim_tokens)
        out = {"op": e["op"], "factor": round(f, 6)}
        for fld in ("pool", "kind", "dtype", "dims", "ranges"):
            if e.get(fld):
                out[fld] = e[fld]
        factors.append(out)
        table.append({"op": e["op"], "pool": e.get("pool"), "phase": phase,
                      "profiled_ms": round(meas, 3), "simulated_ms": round(simulated, 3), "factor": round(f, 4)})
    total = float((kernels_doc.get("denominator") or {}).get("total_ms") or 0.0)
    claimed_ms = sum(t["profiled_ms"] for t in table)
    doc = {"schema": "inferasim.kernel_calibration", "version": 1,
           "source": {"note": "factors from a measured profile; extras = profiled device time no "
                              "calibration entry claims; no A/B result used"},
           "factors": factors}
    if total > claimed_ms > 0:
        doc["extras"] = [{"op": "engine_unclaimed", "pool": "engine",
                          "share": round((total - claimed_ms) / claimed_ms, 6)}]
    if gaps:
        doc["steps"] = gaps
    return doc, table


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kernels", required=True)
    ap.add_argument("--sim-report", required=True, help="the simulated stock run's kernel report")
    ap.add_argument("--opmap", required=True)
    ap.add_argument("--measured-tokens", type=float, required=True)
    ap.add_argument("--sim-tokens", type=float, required=True)
    ap.add_argument("--decode-gap-us", type=float)
    ap.add_argument("--mixed-gap-us", type=float)
    ap.add_argument("--pool-gap", action="append", default=[], metavar="POOL=DECODE_US:MIXED_US")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    gaps = {}
    if a.decode_gap_us is not None:
        gaps["decode_gap_us"] = a.decode_gap_us
    if a.mixed_gap_us is not None:
        gaps["mixed_gap_us"] = a.mixed_gap_us
    for spec in a.pool_gap:
        pool, us = spec.split("=", 1)
        dec, mix = (float(x) for x in us.split(":"))
        gaps.setdefault("pools", {})[pool] = {"decode_gap_us": dec, "mixed_gap_us": mix}
    doc, table = build(read(a.kernels), read(a.sim_report), read(a.opmap),
                       a.measured_tokens, a.sim_tokens, gaps)
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=1)
    print(json.dumps({"entries": table, "extras": doc.get("extras"), "steps": doc.get("steps")}, indent=1))


if __name__ == "__main__":
    main()
