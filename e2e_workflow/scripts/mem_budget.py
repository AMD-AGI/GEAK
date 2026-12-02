#!/usr/bin/env python3
"""Device-memory budget of a candidate kernel: frac * smallest per-rank "avail mem" headroom in the server log.

    python3 mem_budget.py --log <baseline server.log> [--frac 0.05] [--out run/mem_budget.json]
"""
import argparse
import json
import re
import sys

AVAIL = re.compile(r"avail(?:able)? mem(?:ory)?\s*[=:]\s*([0-9.]+)\s*GB", re.I)
FREE = re.compile(r"Free memory on device[^0-9]*([0-9.]+)\s*GiB", re.I)
RANK = re.compile(r"\b(?:TP|rank)\s*(\d+)\b", re.I)


def budget(log_text, frac=0.05):
    last = {}
    for line in log_text.splitlines():
        m = AVAIL.search(line) or FREE.search(line)
        if not m:
            continue
        r = RANK.search(line)
        last[int(r.group(1)) if r else 0] = float(m.group(1))
    if not last:
        return {"max_extra_mem_mb": None, "frac": frac, "per_rank_avail_gb": {}, "min_avail_gb": None,
                "source": "no avail-memory line in the log"}
    lo = min(last.values())
    return {"max_extra_mem_mb": round(frac * lo * 1024, 1), "frac": frac,
            "per_rank_avail_gb": {str(k): v for k, v in sorted(last.items())}, "min_avail_gb": lo,
            "source": "last avail-memory line per rank after start-up"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--log", required=True, help="the baseline server log")
    p.add_argument("--frac", type=float, default=0.05, help="share of the smallest per-rank headroom (default 0.05)")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    with open(a.log, errors="replace") as fh:
        res = budget(fh.read(), a.frac)
    res["log"] = a.log
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=2)
            fh.write("\n")
    print(json.dumps(res))
    return 0 if res["max_extra_mem_mb"] else 1


if __name__ == "__main__":
    sys.exit(main())
