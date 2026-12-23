#!/usr/bin/env python3
"""Turn an AIPerf/AgentX `profile_export.jsonl` into an InferaSim session-replay trace.

    python3 trace.py --export profile_export.jsonl --out PREFIX --block-tokens 64 [--repeat 3]

Writes PREFIX.jsonl (one row per request in start order; row index == simulator request
index) and PREFIX.meta.json (per-row phase and measured start/end/lengths, for score.py).
Only client-side facts from the export are used; no server timing is replayed.

  stream     x_correlation_id; turns of a stream chain by turn_index
  session    the root_correlation_id tree (root stream and its subagent streams)
  prefix     a turn shares floor(previous isl / block) leading blocks with the previous turn
             of its stream; a subagent's first turn shares floor(measured cache read / block)
             blocks with its tree's first request; everything else is unique
  spawn      a subagent's first request hangs off the root-stream request in flight (or
             the latest started) when it was sent
  joins      root turn k+1 waits for the last request of every child spawned by turn k that
             finished before turn k+1 was sent (within --join-slack-ms)
  think      measured start minus the end of everything the request waited on
  --repeat   appends the ledger again after the first (cold caches, offset ids) so a
             fixed measurement window never runs out of sessions
Stdlib only.
"""
import argparse
import json


def load(path, block, slack_ms, drop_warmup):
    recs = []
    for line in open(path):
        r = json.loads(line)
        m, x = r["metadata"], r["metrics"]
        if "input_sequence_length" not in x or m.get("was_cancelled"):
            continue
        if drop_warmup and m["benchmark_phase"] != "profiling":
            continue
        recs.append({
            "stream": m["x_correlation_id"], "root": m["root_correlation_id"],
            "depth": m.get("agent_depth", 0), "turn": m["turn_index"],
            "phase": m["benchmark_phase"],
            "start": m["request_start_ns"] / 1e6, "end": m["request_end_ns"] / 1e6,
            "isl": int(x["input_sequence_length"]["value"]),
            "osl": max(1, int(x["output_sequence_length"]["value"])),
            "cached": int(x.get("usage_prompt_cache_read_tokens", {}).get("value", 0)),
        })
    if not recs:
        raise SystemExit("%s has no completed requests" % path)
    recs.sort(key=lambda r: (r["start"], r["turn"]))
    t0 = recs[0]["start"]
    for i, r in enumerate(recs):
        r["start"] -= t0
        r["end"] -= t0
        r["i"] = i

    by_stream = {}
    for r in recs:
        by_stream.setdefault(r["stream"], []).append(r)
    for lst in by_stream.values():
        lst.sort(key=lambda r: r["turn"])
    tree_first = {}
    for r in recs:
        tree_first.setdefault(r["root"], r["start"])
    sess_of = {root: k for k, root in enumerate(sorted(tree_first, key=tree_first.get))}

    deps, spawn_of = {}, {}
    for lst in by_stream.values():
        for k, r in enumerate(lst):
            if k > 0:
                deps[r["i"]] = {"dep": lst[k - 1]["i"], "joins": [], "after": None}
                continue
            d = {"dep": -1, "joins": [], "after": None}
            parents = by_stream.get(r["root"]) if r["depth"] >= 1 else None
            earlier = [q for q in parents or [] if q["start"] <= r["start"]]
            if earlier:
                p = earlier[-1]
                d["dep"] = p["i"]
                spawn_of[r["i"]] = p["i"]
                if r["start"] < p["end"]:
                    d["after"] = r["start"] - p["start"]
            deps[r["i"]] = d
    children = {}
    for child, parent in spawn_of.items():
        children.setdefault(parent, []).append(child)
    for lst in by_stream.values():
        for k in range(1, len(lst)):
            r, prev = lst[k], lst[k - 1]
            if r["depth"] != 0:
                continue
            for c in children.get(prev["i"], []):
                last = by_stream[recs[c]["stream"]][-1]
                if last["end"] <= r["start"] + slack_ms:
                    deps[r["i"]]["joins"].append(last["i"])

    next_block = [1]
    rows, meta, blocks, first_of_tree = [], [], {}, {}
    for r in recs:
        i, d = r["i"], deps[r["i"]]
        nb = -(-r["isl"] // block)
        src, shared = -1, 0
        stream = by_stream[r["stream"]]
        pos = [q["i"] for q in stream].index(i)
        if pos > 0:
            prev = stream[pos - 1]
            src, shared = prev["i"], min(prev["isl"] // block, nb)
        elif r["depth"] >= 1 and r["root"] in first_of_tree and r["cached"] >= block:
            src = first_of_tree[r["root"]]
            shared = min(r["cached"] // block, blocks[src], nb)
        first_of_tree.setdefault(r["root"], i)
        blocks[i] = nb
        start = next_block[0]
        next_block[0] += nb - shared
        row = {"timestamp": round(r["start"], 3), "input_length": r["isl"],
               "output_length": r["osl"], "hash_ids": list(range(start, start + nb - shared)),
               "sess": sess_of[r["root"]], "dep": d["dep"], "joins": sorted(d["joins"])}
        if shared:
            row["hp"] = [src, shared]
        if d["after"] is not None:
            row["after_start_ms"] = round(max(0.0, d["after"]), 3)
            row["think_ms"] = 0.0
        elif d["dep"] >= 0 or d["joins"]:
            waits = ([recs[d["dep"]]["end"]] if d["dep"] >= 0 else []) + [recs[j]["end"] for j in d["joins"]]
            row["think_ms"] = round(max(0.0, r["start"] - max(waits)), 3)
        else:
            row["think_ms"] = round(max(0.0, r["start"] - tree_first[r["root"]]), 3)
        rows.append(row)
        meta.append({k: r[k] for k in ("i", "phase", "depth", "stream", "start", "end", "isl", "osl", "cached")}
                    | {"sess": row["sess"]})
    return rows, meta


def concat(parts):
    """Append ledgers after one another: ids, sessions, row references and blocks offset."""
    rows_all, meta_all = [], []
    n_off = s_off = b_off = 0
    t_off = 0.0
    for rows, meta in parts:
        rows = [dict(r) for r in rows]
        meta = [dict(m) for m in meta]
        top_block = max((max(r["hash_ids"], default=0) for r in rows), default=0)
        sessions = max(r["sess"] for r in rows) + 1
        for r in rows:
            r["timestamp"] += t_off
            r["sess"] += s_off
            r["dep"] = r["dep"] + n_off if r["dep"] >= 0 else -1
            r["joins"] = [j + n_off for j in r["joins"]]
            if "hp" in r:
                r["hp"] = [r["hp"][0] + n_off, r["hp"][1]]
            r["hash_ids"] = [h + b_off for h in r["hash_ids"]]
        for m in meta:
            m["i"] += n_off
            m["sess"] += s_off
            m["start"] += t_off
            m["end"] += t_off
        t_end = max(r["timestamp"] for r in rows) + 1000.0
        rows_all += rows
        meta_all += meta
        n_off += len(rows)
        s_off += sessions
        b_off += top_block + 1
        t_off = t_end
    return rows_all, meta_all


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--export", required=True, help="AIPerf profile_export.jsonl")
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--block-tokens", type=int, required=True,
                    help="the server's KV page / radix block size in tokens")
    ap.add_argument("--join-slack-ms", type=float, default=50.0)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--no-warmup", action="store_true", help="drop warm-up requests")
    a = ap.parse_args(argv)
    one = load(a.export, a.block_tokens, a.join_slack_ms, a.no_warmup)
    rows, meta = concat([one] * max(1, a.repeat))
    with open(a.out + ".jsonl", "w") as fh:
        for row in rows:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
    with open(a.out + ".meta.json", "w") as fh:
        json.dump(meta, fh)
    prof = [m for m in meta if m["phase"] == "profiling"]
    print(json.dumps({"rows": len(rows), "profiling": len(prof),
                      "sessions": len({m["sess"] for m in meta}),
                      "profiling_output_tokens": sum(m["osl"] for m in prof)}))


if __name__ == "__main__":
    main()
