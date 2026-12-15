#!/usr/bin/env python3
"""Lightweight gsm8k accuracy eval against an OpenAI-compatible /v1 server (greedy, exact_match).

Mirrors the SemiAnalysis InferenceX gsm8k task (lm-eval gsm8k.yaml): 5-shot, do_sample=false /
temperature=0, answer on the last line as "#### <number>", scored as two lm-eval filters:
strict-match (last "#### N") and flexible-extract (last number). The primary score is strict-match.
The full test set is graded by default, as InferenceX does; --limit samples a subset with a FIXED
seed so both servers see the IDENTICAL problems (a screen only).
Differences from lm-eval: the first k train items are the shots (lm-eval samples them).

With --reference <other run's --out file> and --floor, it also applies the InferenceX admission
rule: both filters >= floor (validate_scores.py checks every exact_match metric) and strict-match
not materially weaker than the reference, reference - candidate > 2*sqrt(se_c^2 + se_r^2) with
binomial SE (reviewer Check 2(b)).

Self-contained (requests + datasets only) so there is no lm-eval dependency to install/break.

Usage:
  python3 gsm8k_eval.py --base-url http://127.0.0.1:30000/v1 --model <path> \
      --out <dir>/gsm8k.json [--fewshot 5] [--max-tokens N] [--concurrency 32] \
      [--reference <stock>/gsm8k.json --floor 0.90]
Prints a final line:  GSM8K_EXACT_MATCH=<0..1>   (strict-match)
"""
import argparse, json, math, os, re, sys, random, time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from datasets import load_dataset

# lm-eval gsm8k.yaml filters and exact_match settings (InferenceX infx/evals/gsm8k.yaml).
STRICT_RE = re.compile(r"#### (\-?[0-9\.\,]+)")           # strict-match: last "#### N"
FLEX_RE = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")       # flexible-extract: last number
IGNORE = [r",", r"\$", r"(?s).*#### ", r"\.$"]             # regexes_to_ignore, in order
INVALID = "[invalid]"

def _clean(s):
    for pattern in IGNORE:
        s = re.sub(pattern, "", s)
    return s.lower()                                       # ignore_case: true

def _last(regex, text):
    ms = regex.findall(text)
    if not ms:
        return INVALID
    m = ms[-1]
    return next((g for g in m if g), INVALID) if isinstance(m, tuple) else m

def gold_answer(a):
    return _clean(a)

def strict_pred(text):
    return _last(STRICT_RE, text)

def flexible_pred(text):
    return _last(FLEX_RE, text)

def is_correct(pred, gold):
    return pred != INVALID and _clean(pred) == gold

def binomial_se(p, n):
    return math.sqrt(p * (1 - p) / n) if n else 0.0

def admission(cand, ref, floor):
    """InferenceX gate: every exact_match filter meets the floor (validate_scores.py), and
    strict-match is not materially weaker than the reference (reviewer Check 2(b))."""
    c, r = cand["em_strict"], ref["em_strict"]
    margin = 2 * math.sqrt(cand["se_strict"] ** 2 + ref["se_strict"] ** 2)
    weaker = (r - c) > margin
    above = min(c, cand.get("em_flexible", c)) >= floor
    return {"reference_em_strict": r, "floor": floor, "above_floor": above, "margin": margin,
            "materially_weaker": weaker, "pass": above and not weaker}

def build_fewshot(train, k):
    shots = []
    for i in range(k):
        q = train[i]["question"].strip()
        a = train[i]["answer"].strip()  # includes reasoning + "#### N"
        shots.append(f"Question: {q}\nEnd your response with the answer on the last line, formatted as: #### [number]\nAnswer: {a}")
    return "\n\n".join(shots)

def ask(base_url, model, prompt, max_tokens, timeout=1800):
    r = requests.post(base_url.rstrip("/") + "/chat/completions",
        json={"model": model, "messages": [{"role": "user", "content": prompt}],
              "temperature": 0.0, "top_p": 1.0, "max_tokens": max_tokens, "seed": 0},
        timeout=timeout)
    r.raise_for_status()
    msg = r.json()["choices"][0]["message"]
    # MiniMax-M3 is a REASONING model: the chat response splits into `content` (final answer) and
    # `reasoning_content` (the CoT), and `content` is often None when the answer falls inside the reasoning
    # or the response is truncated. Combine BOTH (never None) so the "#### N" is found wherever it lands —
    # this fixes the TypeError crash on None content and the truncation-driven accuracy decay.
    # reasoning FIRST, content LAST: the final answer is in `content`, so the flexible "last number"
    # fallback in extract_pred() must see content at the end.
    return ((msg.get("reasoning_content") or "") + "\n" + (msg.get("content") or "")).strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)            # e.g. http://127.0.0.1:30000/v1
    ap.add_argument("--model", required=True)               # served model name/path
    ap.add_argument("--limit", type=int, default=None)      # subset size for a screen; default: full test set
    ap.add_argument("--fewshot", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=1024)   # reasoning model needs room to finish CoT + answer
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--reference", default="")              # another run's --out file
    ap.add_argument("--floor", type=float, default=0.90)     # InferenceX thresholds.yaml gsm8k default
    a = ap.parse_args()

    ds = load_dataset("openai/gsm8k", "main")
    train, test = ds["train"], ds["test"]
    idx = list(range(len(test)))
    random.Random(a.seed).shuffle(idx)            # FIXED seed -> same subset for baseline & cand
    if a.limit is not None:
        idx = idx[: a.limit]
    fewshot = build_fewshot(train, a.fewshot)

    def one(i):
        q = test[i]["question"].strip()
        gold = gold_answer(test[i]["answer"])
        prompt = fewshot + "\n\n" + f"Question: {q}\nEnd your response with the answer on the last line, formatted as: #### [number]\nAnswer:"
        try:
            out = ask(a.base_url, a.model, prompt, a.max_tokens)
        except Exception as e:
            return i, gold, INVALID, INVALID, f"ERR:{str(e)[:80]}"
        return i, gold, strict_pred(out), flexible_pred(out), out[-200:]

    results, correct, flexible = [], 0, 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        futs = [ex.submit(one, i) for i in idx]
        for n, f in enumerate(as_completed(futs), 1):
            i, gold, pred, flex, tail = f.result()
            ok, ok_flex = is_correct(pred, gold), is_correct(flex, gold)
            correct += int(ok)
            flexible += int(ok_flex)
            results.append({"idx": i, "gold": gold, "pred": pred, "ok": ok, "pred_flexible": flex, "ok_flexible": ok_flex})
            if n % 25 == 0:
                print(f"  [gsm8k] {n}/{len(idx)} running acc={correct/n:.4f}", file=sys.stderr)
    n = len(idx)
    score = correct / n if n else 0.0
    em_flex = flexible / n if n else 0.0
    summary = {"task": "gsm8k", "exact_match": score, "n": n, "correct": correct,
               "em_strict": score, "em_flexible": em_flex, "n_eff": n,
               "se_strict": binomial_se(score, n), "se_flexible": binomial_se(em_flex, n),
               "fewshot": a.fewshot, "greedy": True, "seed": a.seed, "limit": a.limit,
               "base_url": a.base_url, "elapsed_s": round(time.time() - t0, 1)}
    if a.reference:
        with open(a.reference) as f:
            summary["admission"] = admission(summary, json.load(f)["summary"], a.floor)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            json.dump({"summary": summary, "results": results}, f, indent=1)
    print(json.dumps(summary))
    print(f"GSM8K_EXACT_MATCH={score:.4f}")

if __name__ == "__main__":
    main()
