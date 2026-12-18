#!/usr/bin/env python3
"""Compact per-kernel summary of rocprofv3 --pmc counter_collection CSVs.

Usage: pmc_summarize.py <dir> [<dir> ...]      (each dir holds a *_counter_collection.csv, searched recursively)
Env:   PMC_KERNEL_REGEX  only keep kernels whose name matches (default: all)
       PMC_TOP           kernels to show, ranked by total duration (default 5)

Reports medians over dispatches. It does not interpret counters; unit caveats live in the profiling guide
(e.g. SQ_WAVE_CYCLES is in quad-cycles; SQC_LDS_* are emulated per-SIMD counters).
"""
import csv
import glob
import os
import re
import statistics as st
import sys
from collections import defaultdict


def main(dirs):
    files = []
    for d in dirs:
        files += glob.glob(os.path.join(d, "**", "*counter_collection.csv"), recursive=True)
    if not files:
        print("(no counter_collection.csv found)")
        return 0
    rx = re.compile(os.environ["PMC_KERNEL_REGEX"]) if os.environ.get("PMC_KERNEL_REGEX") else None
    top = int(os.environ.get("PMC_TOP", "5"))
    vals = defaultdict(lambda: defaultdict(list))   # kernel -> counter -> [values]
    dur = defaultdict(dict)                         # kernel -> dispatch_key -> ms
    meta = {}
    for f in sorted(files):
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                k = r["Kernel_Name"]
                if rx and not rx.search(k):
                    continue
                vals[k][r["Counter_Name"]].append(float(r["Counter_Value"]))
                dur[k][(f, r["Dispatch_Id"])] = (int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e6
                meta[k] = (r.get("Grid_Size"), r.get("Workgroup_Size"), r.get("LDS_Block_Size"),
                           r.get("VGPR_Count"), r.get("Accum_VGPR_Count"), r.get("SGPR_Count"))
    ranked = sorted(vals, key=lambda k: -sum(dur[k].values()))[:top]
    for k in ranked:
        g = meta[k]
        print(f"\n{k[:110]}")
        print(f"  dispatches={len(dur[k])}  mean_ms={st.mean(dur[k].values()):.3f}  "
              f"grid={g[0]} wg={g[1]} lds_static={g[2]} vgpr={g[3]} agpr={g[4]} sgpr={g[5]}")
        for c in sorted(vals[k]):
            v = vals[k][c]
            print(f"  {c:<26} median={st.median(v):.6g}  min={min(v):.6g}  max={max(v):.6g}  n={len(v)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["."]))
