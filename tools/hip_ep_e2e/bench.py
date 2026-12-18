#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""End-to-end timing of an OGA model on hip-ep packages, and the A/B gate.

Each measurement is one `model_benchmark` process:
    --prompt_file <L tokens of data/parity_text.txt> -g <gen> -r <reps> -w 1 -b 1
A prompt file skips model_benchmark's untimed token-by-token prompt generation
(what `-l` alone does). --use_random_tokens would too, but on Qwen3.8-27B
(qwen3_5_text) it intermittently fails with "Not enough image_grid_thw data for
image tokens". The run's TTFT and decode numbers are its p50 over the repetitions. A package's
number for a length is the median of its runs. Packages alternate ABBA across
rounds so slow drift (thermals) lands on both sides.

    python3 bench.py ab --model M --base A --cand B --out DIR [--lens 1024,2048] [--noise-from AA.json]
"""
import argparse
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hipep_env  # noqa: E402

TEXT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "parity_text.txt")

# A section header ("Prompt processing (time to first token):") is followed by indented
# "stat (unit): value" lines. The gate reads each section's p50, in microseconds.
_SECTIONS = {"Prompt processing": "ttft_us_p50", "Token generation": "decode_us_p50"}
_P50_RE = re.compile(r"^\s+p50 \(us\):\s*([0-9.eE+-]+)")
_HEAD_RE = re.compile(r"^Batch size: \d+, prompt tokens: (\d+), tokens to generate: (\d+)")


def parse_model_benchmark(text):
    """TTFT and decode p50 (us) and the token counts of model_benchmark's stdout. Raises
    ValueError if either p50 is missing."""
    out, key = {}, None
    for line in text.splitlines():
        m = _HEAD_RE.match(line)
        if m:
            out["prompt_tokens"], out["gen_tokens"] = map(int, m.groups())
        elif not line.startswith((" ", "\t")):
            key = next((v for k, v in _SECTIONS.items() if line.startswith(k)), None)
        elif key and (m := _P50_RE.match(line)):
            out[key] = float(m.group(1))
    for name, key in _SECTIONS.items():
        if key not in out:
            raise ValueError(f"model_benchmark output has no '{name}' p50")
    return out


def prompt_file(model, length, out_dir):
    """The first `length` tokens of the fixed text, cut with the model's tokenizer.json."""
    path = os.path.join(out_dir, f"prompt_{length}.txt")
    if not os.path.exists(path):
        import tokenizers
        tok = tokenizers.Tokenizer.from_file(os.path.join(model, "tokenizer.json"))
        with open(TEXT) as f:
            ids = tok.encode(f.read()).ids
        if len(ids) < length:
            raise ValueError(f"{TEXT} has {len(ids)} tokens, need {length}")
        with open(path, "w") as f:
            f.write(tok.decode(ids[:length]))
    return path


def run_once(env, model, length, gen, reps, log_path, timeout=3600):
    """One model_benchmark process under the serving lock. Returns the parse."""
    exe = os.path.join(env.pkg, "bin", "model_benchmark")
    out_dir = os.path.dirname(os.path.abspath(log_path))
    prompt = prompt_file(model, length, out_dir)
    args = ["-i", model, "--prompt_file", prompt, "-g", str(gen), "-r", str(reps),
            "-w", "1", "-b", "1"]
    p = hipep_env.run_logged("model_benchmark", env, hipep_env.pkg_argv(env, exe, args),
                             hipep_env.pkg_home(out_dir, env.pkg), log_path, timeout=timeout)
    res = parse_model_benchmark(p.stdout)
    if abs(res.get("prompt_tokens", 0) - length) > 8:
        raise RuntimeError(f"prompt has {res.get('prompt_tokens')} tokens, expected about "
                           f"{length}; log: {log_path}")
    return res


def run_order(rounds):
    """ABBA: round r runs (a, b) when r is even, (b, a) when odd."""
    return [("a", "b") if r % 2 == 0 else ("b", "a") for r in range(rounds)]


def gate(base, cand, noise, lens=(1024, 2048)):
    """A/B verdict. base/cand: {L: {"ttft": [us per run], "decode": [us per run]}};
    noise: {"ttft": band, "decode": band}. Accepted when the candidate wins one metric
    beyond its band at every length and holds the other within its band."""
    per_len = {}
    for L in lens:
        tb, tc = statistics.median(base[L]["ttft"]), statistics.median(cand[L]["ttft"])
        db, dc = statistics.median(base[L]["decode"]), statistics.median(cand[L]["decode"])
        row = {"ttft_base": tb, "ttft_cand": tc, "ttft_gain": (tb - tc) / tb,
               "decode_base": db, "decode_cand": dc, "decode_delta": (dc - db) / db}
        row["ttft_win"] = row["ttft_gain"] > noise["ttft"]
        row["ttft_held"] = row["ttft_gain"] >= -noise["ttft"]
        row["decode_win"] = -row["decode_delta"] > noise["decode"]
        row["decode_held"] = row["decode_delta"] <= noise["decode"]
        per_len[L] = row
    rows = per_len.values()
    won = [m for m, held in (("ttft", "decode_held"), ("decode", "ttft_held"))
           if all(r[f"{m}_win"] and r[held] for r in rows)]
    return {"accepted": bool(won), "won": won, "per_len": per_len, "noise": noise}


# A band wider than this means the box moved more between two runs of the SAME package than any
# candidate this work produces moves it (a table refresh is about 10% of TTFT), so every gate would
# reject regardless of merit. Measuring anyway costs hours per lane, so refuse up front instead.
MAX_BAND = 0.05
# The band never narrows below this: two runs of one package always differ a little.
MIN_BAND = 0.01


def noise_band(aa_gate):
    """Per-metric noise band from an A/A gate: the largest |delta| over lengths, at least MIN_BAND."""
    rows = aa_gate["per_len"].values()
    return {"ttft": max([MIN_BAND] + [abs(r["ttft_gain"]) for r in rows]),
            "decode": max([MIN_BAND] + [abs(r["decode_delta"]) for r in rows])}


def _too_noisy_message(band, where):
    return ("[ab] the A/A band is "
            + ", ".join(f"{m} {100 * band[m]:.2f}%" for m in too_noisy(band))
            + f", above the {100 * MAX_BAND:.0f}% ceiling. Between two runs of the SAME package "
            f"this box moved more than a real candidate does ({where}), so no verdict measured now "
            "would mean anything. Re-run when the box is quiet.")


def too_noisy(band):
    """The metrics whose A/A band is too wide for any candidate to clear it. Sorted, empty when
    the box is quiet enough to measure on."""
    return sorted(m for m, v in band.items() if v > MAX_BAND)


def collect(env_by_side, model, lens, gen, reps, rounds, out_dir):
    """Run every side at every length, ABBA across rounds. Returns {side: {L: {...}}}."""
    os.makedirs(out_dir, exist_ok=True)
    samples = {s: {L: {"ttft": [], "decode": [], "runs": []} for L in lens} for s in env_by_side}
    for r, order in enumerate(run_order(rounds)):
        for side in order:
            if side not in env_by_side:
                continue
            for L in lens:
                log = os.path.join(out_dir, f"r{r}_{side}_l{L}.log")
                res = run_once(env_by_side[side], model, L, gen, reps, log)
                print(f"[bench] round {r} {side} L={L}: ttft p50 {res['ttft_us_p50'] / 1e3:.1f} ms, "
                      f"decode p50 {res['decode_us_p50'] / 1e3:.2f} ms/token", flush=True)
                s = samples[side][L]
                s["ttft"].append(res["ttft_us_p50"])
                s["decode"].append(res["decode_us_p50"])
                s["runs"].append(res)
    return samples


def _lens(s):
    lens = [int(x) for x in s.split(",") if x.strip()]
    if not lens or min(lens) < 1:
        raise argparse.ArgumentTypeError(f"expected positive lengths like 1024,2048, got {s!r}")
    return lens


def _positive(s):
    if int(s) < 1:
        raise argparse.ArgumentTypeError(f"expected at least 1, got {s}")
    return int(s)


def canonical_row(res, isl, osl):
    """One model_benchmark parse in bench_e2e.sh's canonical row form.

    The dispatcher medians one scalar per row; decode p50 is microseconds per token, so a single
    stream's output throughput is its reciprocal. TTFT rides along as median_ttft_ms, the axis a
    prefill win moves (E2E_METRIC=ttft).
    """
    tpot_ms = res["decode_us_p50"] / 1e3
    return {"output_throughput": 1e3 / tpot_ms if tpot_ms else 0.0,
            "median_ttft_ms": res["ttft_us_p50"] / 1e3,
            "median_tpot_ms": tpot_ms,
            "isl": res.get("prompt_tokens", isl), "osl": res.get("gen_tokens", osl),
            "backend": "hip_ep"}


def run_cmd(a):
    """One measurement of HIPEP_PKG, appended to --result: the hip_ep adapter's bench step."""
    res = run_once(hipep_env.Env.from_environ(), a.model, a.isl, a.osl, a.reps, a.log)
    row = canonical_row(res, a.isl, a.osl)
    with open(a.result, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"[run] ttft {row['median_ttft_ms']:.1f} ms, decode {row['median_tpot_ms']:.3f} ms/token, "
          f"{row['output_throughput']:.2f} tok/s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="one measurement of HIPEP_PKG, in the dispatcher's row format")
    r.add_argument("--model", required=True)
    r.add_argument("--result", required=True)
    r.add_argument("--log", required=True)
    r.add_argument("--isl", type=_positive, default=1024)
    r.add_argument("--osl", type=_positive, default=128)
    r.add_argument("--reps", type=_positive, default=3)
    p = sub.add_parser("ab")
    p.add_argument("--model", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--cand", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--lens", type=_lens, default="1024,2048")
    p.add_argument("--gen", type=_positive, default=128)
    p.add_argument("--reps", type=_positive, default=3)
    p.add_argument("--rounds", type=_positive, default=2)
    p.add_argument("--aa", action="store_true",
                   help="this run is the A/A (the release against its own rebuild): its spread is "
                        "the band, so judge it against the ceiling and mark it for --noise-from")
    p.add_argument("--noise-from", default=None,
                   help="an A/A ab.json; each metric's band is its spread, at least "
                        f"{100 * MIN_BAND:.0f}%%")
    a = ap.parse_args()
    if a.cmd == "run":
        return run_cmd(a)
    path = hipep_env.fresh(os.path.join(a.out, "ab.json"))
    envs = {"a": hipep_env.Env.from_environ(a.base), "b": hipep_env.Env.from_environ(a.cand)}
    noise, noise_source = {"ttft": MIN_BAND, "decode": MIN_BAND}, "default"
    if a.noise_from:
        with open(a.noise_from) as f:
            aa = json.load(f)
        if not aa.get("is_aa"):
            raise SystemExit(f"--noise-from {a.noise_from} was not run with --aa, so its spread is "
                             "a real difference between two packages, not this box's noise; using "
                             "it as the band would hide exactly what this gate is for")
        # The band it wrote is the band we use; recomputing is the compat path for an ab.json
        # written before that field existed.
        noise, noise_source = aa.get("band") or noise_band(aa["gate"]), "measured"
        if too_noisy(noise):
            raise SystemExit(_too_noisy_message(noise, a.noise_from))
    s = collect(envs, a.model, a.lens, a.gen, a.reps, a.rounds, a.out)
    g = gate(s["a"], s["b"], noise, lens=a.lens)
    res = {"model": a.model, "base": hipep_env.pkg_info(envs["a"].pkg), "cand": hipep_env.pkg_info(envs["b"].pkg),
           "gen": a.gen, "reps": a.reps, "rounds": a.rounds, "gate": g, "samples": s,
           "band": noise_band(g),  # the band these deltas set when this A/B is an A/A
           "is_aa": bool(a.aa), "noise_source": noise_source}
    for L, r in g["per_len"].items():
        print(f"[ab] L={L}: TTFT {r['ttft_base'] / 1e3:.1f} -> {r['ttft_cand'] / 1e3:.1f} ms "
              f"({100 * r['ttft_gain']:+.2f}%), decode {r['decode_base'] / 1e3:.2f} -> "
              f"{r['decode_cand'] / 1e3:.2f} ms ({100 * r['decode_delta']:+.2f}%)")
    print(f"[ab] noise band ({noise_source}) TTFT {100 * noise['ttft']:.2f}%, "
          f"decode {100 * noise['decode']:.2f}%: "
          f"{'ACCEPTED (' + ' and '.join(g['won']) + ')' if g['accepted'] else 'REJECTED'}")
    res["too_noisy"] = too_noisy(res["band"]) if a.aa else []
    hipep_env.write_json(path, res)
    print(f"[bench] wrote {path}")
    # An A/A IS the band measurement, so judge it here rather than waiting for someone to pass it
    # back with --noise-from: a box this noisy cannot grade anything, and the lanes cost hours.
    if res["too_noisy"]:
        raise SystemExit(_too_noisy_message(res["band"], path))


if __name__ == "__main__":
    main()
