#!/usr/bin/env python3
"""Score an InferaSim session replay against the measured export it was built from.

    python3 score.py --meta PREFIX.meta.json --dump des_dump.jsonl --gpus 4 \
        [--export profile_export.jsonl] [--window-s 3600] [--out score.json]

The replay must have been run with INFERASIM_DES_DUMP=<des_dump.jsonl>. Simulated numbers
are read over the same window length as the measurement, starting when the last warm-up
request finished. With --export the measured side is computed the same way from the
export's profiling phase. Every number is labelled `simulated` or `measured`.

  output_tps / total_tps   output (input+output) tokens of requests finishing in the window,
                           per second and per GPU
  interactivity            per request (output tokens - 1) / (finish - first visible token);
                           p10 is the slow end (InferenceX's reported "p90 interactivity")
Stdlib only.
"""
import argparse
import json


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def spread(values):
    return {"mean": sum(values) / len(values) if values else None,
            "p10": pct(values, 0.10), "p50": pct(values, 0.50), "p90": pct(values, 0.90)}


def measured(path, gpus, window_s=None):
    rows = []
    for line in open(path):
        r = json.loads(line)
        m, x = r["metadata"], r["metrics"]
        if m["benchmark_phase"] != "profiling" or "input_sequence_length" not in x or m.get("was_cancelled"):
            continue
        rows.append((m["request_start_ns"] / 1e9, m["request_end_ns"] / 1e9,
                     x["input_sequence_length"]["value"], x["output_sequence_length"]["value"],
                     x["time_to_first_token"]["value"], x["request_latency"]["value"]))
    lo, hi = min(r[0] for r in rows), max(r[1] for r in rows)
    win = window_s or (hi - lo)
    inwin = [r for r in rows if r[1] <= lo + win]
    out_tok, in_tok = sum(r[3] for r in inwin), sum(r[2] for r in inwin)
    iv = [1000.0 * (o - 1) / (lat - ft) for _, _, _, o, ft, lat in rows if o > 1 and lat > ft]
    return {"basis": "measured", "window_s": win, "requests": len(inwin),
            "output_tps_per_gpu": out_tok / win / gpus, "total_tps_per_gpu": (in_tok + out_tok) / win / gpus,
            "interactivity": spread(iv), "ttft_s": spread([r[4] / 1000.0 for r in rows])}


def simulated(meta_path, dump_path, gpus, window_s):
    phase = {m["i"]: m["phase"] for m in json.load(open(meta_path))}
    done = [d for d in (json.loads(line) for line in open(dump_path)) if d.get("fin", -1) >= 0]
    prof = [d for d in done if phase.get(d["idx"]) == "profiling"]
    barrier = max((d["fin"] for d in done if phase.get(d["idx"]) != "profiling"), default=0.0)
    inwin = [d for d in prof if barrier <= d["fin"] <= barrier + window_s * 1000.0]
    out_tok, in_tok = sum(d["olen"] for d in inwin), sum(d["plen"] for d in inwin)
    iv = [1000.0 * (d["olen"] - 1) / (d["fin"] - d["vis"]) for d in prof if d["olen"] > 1 and d["fin"] > d["vis"]]
    return {"basis": "simulated", "window_s": window_s, "barrier_s": barrier / 1000.0,
            "requests": len(inwin), "profiling_completed": len(prof),
            "profiling_total": sum(1 for p in phase.values() if p == "profiling"),
            "output_tps_per_gpu": out_tok / window_s / gpus,
            "total_tps_per_gpu": (in_tok + out_tok) / window_s / gpus,
            "prefix_cached_fraction": (sum(d["cached"] for d in prof) / max(1, sum(d["plen"] for d in prof))),
            "interactivity": spread(iv), "ttft_s": spread([(d["vis"] - d["arr"]) / 1000.0 for d in prof])}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--meta", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--gpus", type=int, required=True)
    ap.add_argument("--export", help="measured profile_export.jsonl to score against")
    ap.add_argument("--window-s", type=float, help="measurement window; default: the export's")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    meas = measured(a.export, a.gpus, a.window_s) if a.export else None
    window = a.window_s or (meas or {}).get("window_s")
    if not window:
        raise SystemExit("give --window-s or --export")
    doc = {"simulated": simulated(a.meta, a.dump, a.gpus, window), "measured": meas}
    if meas:
        doc["ratio_simulated_over_measured"] = {
            k: doc["simulated"][k] / meas[k] for k in ("output_tps_per_gpu", "total_tps_per_gpu") if meas[k]}
    text = json.dumps(doc, indent=1)
    if a.out:
        open(a.out, "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
