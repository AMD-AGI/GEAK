#!/usr/bin/env python3
"""ref_summary -- UNPINNED method helper: the JSON summary of a task's cached live reference that
``plan_controls.py --ref`` reads (MKUT8 T13 / T15 tools/ref_summary.py, merged).

  python3 -B layer/tools/ref_summary.py --task T --out ref.json [--rank 0]

Run it in the framework container (torch loads the cache) after ``mkut.py run --step capture``: it reads
``synth_ref.cached(task, meta, rank)`` through the task's own ``mk_ut/synth_ref.py`` (the reference of the CURRENT
cache key; none = run the capture first). Output::

  {"call_names": [...], "framework": {...},
   "steps": [{"boundaries": {"<boundary>": [<call desc>, ...]}, "extra": {...}}, ...]}

Tensors become ``{"shape", "dtype"}``; other non-JSON objects their type name. Nothing is written into the task.
"""
import argparse
import importlib.util
import json
import os
import sys

sys.dont_write_bytecode = True


def desc(x):
    """``x`` as JSON: a tensor as ``{shape, dtype}``, containers recursively, scalars / None / str as they are."""
    if hasattr(x, "shape") and hasattr(x, "dtype") and not isinstance(x, (int, float, str)):
        return {"shape": [int(d) for d in x.shape], "dtype": str(x.dtype).replace("torch.", "")}
    if isinstance(x, dict):
        return {str(k): desc(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [desc(v) for v in x]
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    return type(x).__name__


def summarize(ref):
    """The ``--ref`` summary of one rank's live reference (dict with ``steps``)."""
    return {"call_names": desc(ref.get("call_names")), "framework": desc(ref.get("framework") or {}),
            "steps": [{"boundaries": {str(n): desc(list(c or [])) for n, c in (st.get("boundaries") or {}).items()},
                       "extra": desc(st.get("extra") or {})} for st in ref.get("steps") or []]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=0)
    a = ap.parse_args(argv)
    task = os.path.abspath(a.task)
    spec = importlib.util.spec_from_file_location("_rs_synth_ref", os.path.join(task, "mk_ut", "synth_ref.py"))
    sr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sr)
    with open(os.path.join(task, "meta.json")) as fh:
        meta = json.load(fh)
    ref = sr.cached(task, meta, a.rank)
    if ref is None:
        print(f"REF_SUMMARY: FAIL no cached live reference for rank {a.rank} under the current key ({sr.status(task)}): "
              "run `mkut.py run --task T --gpu-ids G --only capture` first")
        return 1
    s = summarize(ref)
    with open(a.out, "w") as fh:
        json.dump(s, fh, indent=1)
    b = sorted({n for st in s["steps"] for n in st["boundaries"]})
    print(f"REF_SUMMARY: OK {len(s['steps'])} steps, boundaries {b} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
