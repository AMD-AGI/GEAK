"""The whole-layer case manifest of a UT-lite task (``ut_manifest.json``, docs/ut_lite_design.md §3.1).

A lite task's unittest is fixed by this manifest and the seeds in it: every case is a run of consecutive decode
steps at one (regime, width, ctx). The live reference is recorded from it by the in-process truncated model
(``input_source: prefix``, ``prefix_live.py`` via ``synth_ref.py``).

Schema ``mk.ut_manifest/1``::

  {"schema": "mk.ut_manifest/1", "dims": ["regime", "width", "ctx"], "seed": 0, "input_source": "prefix",
   "layer_cases": [{"sig": "w1_ctx1024", "regime": "decode", "width": 1, "ctx": 1024, "steps": 7,
                    "seeds": [0], "roles": ["timing", "correctness"]}, ...,
                   {"sig": "w1_ctx1023_compressedge", ..., "roles": ["correctness"], "boundary": "compress_edge"}],
   "sequence": {"steps": 5, "min_steps": 4, "from": "w1_ctx1024"},
   "inputs": {"tokens": {"kind": "text" | "random_ids", ...}, "layer_args": ...},
   "kv": {"fill": "prefill", ...}, "weights_source": "checkpoint",
   "workload": {"weighting": "uniform" | "observed", "weights": {sig: w}, "evidence": ...
                [, "normalization", "excluded_step_types", "excluded_weight" (a from-kf decode-only workload),
                 "grid_override" (from-kf --widths / --contexts)]},
   "multi_rank": {"tp": 4, "required_gpu_count": 4},
   "generator": {"script": "prefix_live.py", "version": <prefix_live.VERSION>, "synth_ref": <synth_ref.GENERATOR_VERSION>}}

``sig`` is the DecoderCases sig (``w{width}_ctx{ctx}``): the harness's eager / random / timing cases are named
the same way. A deployment case's ``ctx`` is
the bucket; its steps run at seq_len ctx + 1 .. ctx + steps (positions ctx .. ctx + steps - 1). Compress-edge
cases (``--compress-ratios``) are correctness-only.

Subcommands::

  ut_manifest.py generate --task T [--steps N] [--seed S] [--tokens text|random_ids] [--compress-ratios R,..] [--out PATH]
  ut_manifest.py validate --task T [--manifest PATH]
  ut_manifest.py sha --task T
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = "mk.ut_manifest/1"
DIMS = ["regime", "width", "ctx"]
DEFAULT_STEPS = 7          # freeze_spec --steps 8 records 7 decode calls per (ctx, width) (the first is prefill)
MIN_STEPS = 4              # DecoderCases.min_seq_steps
EAGER_PER_SIG = 2          # DecoderCases.eager_per_sig
SEQ_STEPS = 5              # DecoderCases.seq_steps
SLACK = 8                  # cases_vllm.steps_near slack (seq_len within slack of ctx + 1)


def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _write_json(path, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1)
        fh.write("\n")
    os.replace(tmp, path)


def manifest_path(task):
    return os.path.join(os.path.abspath(task), "ut_manifest.json")


def load(task, path=None):
    m = _json(path or manifest_path(task))
    if m is None:
        raise FileNotFoundError(f"{path or manifest_path(task)}: no UT-lite manifest (ut_manifest.py generate)")
    return m


def sha(manifest):
    """sha256 of the manifest's canonical json (the ref cache key and the pin of what the cases are)."""
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sig_of(width, ctx, tag=None):
    return f"w{int(width)}_ctx{int(ctx)}" + (f"_{tag}" if tag else "")


DECODE = (None, "", "decode")   # a decode case: regime / KF step_type absent, empty or "decode"


def is_decode(value):
    """True for a decode regime / KF ``step_type`` (absent, empty or ``decode``)."""
    return value in DECODE


def require_decode(value, where):
    """K3 defence: raise RuntimeError when a non-decode regime / KF step_type (``prefill_chunk``, ``target_verify``,
    ``draft``, ...) reaches ``where``. The layer UT builds decode batches only (ForwardMode.DECODE /
    max_query_len=1); such a case is refused, never run as decode."""
    if not is_decode(value):
        raise RuntimeError(f"non-decode case ({value!r}) reached {where}: the layer UT builds decode batches only "
                           "(ForwardMode.DECODE / max_query_len=1)")
    return value


def require_decode_task(task, where):
    """``require_decode`` on every ``ut_manifest.json`` layer_cases[].regime and ``freeze_spec.json``
    kf.cases[].step_type of ``task`` (missing files: nothing to check). kf.excluded_cases are not cases."""
    task = os.path.abspath(task)
    man = _json(manifest_path(task), {})
    for c in (man.get("layer_cases") if isinstance(man, dict) else None) or []:
        if isinstance(c, dict):
            require_decode(c.get("regime"), f"{where} (ut_manifest.json case {c.get('sig')})")
    spec = _json(os.path.join(task, "freeze_spec.json"), {})
    kf = spec.get("kf") if isinstance(spec, dict) else None
    for c in (kf.get("cases") if isinstance(kf, dict) else None) or []:
        if isinstance(c, dict):
            require_decode(c.get("step_type"), f"{where} (freeze_spec.json kf case {c.get('sig')})")


def excluded_step_types(task):
    """``freeze_spec.json`` kf.excluded_step_types of ``task`` (the KF step types from-kf did not freeze), [] if none."""
    spec = _json(os.path.join(os.path.abspath(task), "freeze_spec.json"), {})
    kf = spec.get("kf") if isinstance(spec, dict) else None
    got = kf.get("excluded_step_types") if isinstance(kf, dict) else None
    return [str(x) for x in got] if isinstance(got, list) else []


TOKEN_KINDS = ("random_ids", "text")
TEXT_ORDERS = ("cycle", "cycle_shuffle")     # prefix_live.TEXT_ORDERS (inputs.tokens.order of a text source; R2)
PREFIX_WEIGHTS = ("checkpoint", "seeded")


def compress_cases(contexts, widths, ratios, steps, seed0):
    """A layer with compressed KV caches (DeepSeek-V4 csa / hca: one entry per ``ratio`` tokens):
    the deployment case at the smallest bucket c0 already starts its decode on a history of c0 tokens (c0 = 0 mod every
    ratio of a power-of-two bucket); this adds the run whose history is c0 - 1 tokens (= ratio - 1 mod every ratio
    dividing c0), whose FIRST decode step closes a compression group -- the prefill-written partial state handed to a
    decode step's compressor. Correctness only."""
    out = []
    c0, w0 = min(contexts), min(widths)
    rs = sorted({int(r) for r in ratios or [] if int(r) > 1})
    if not rs:
        return out
    for r in rs:
        if c0 % r:
            raise ValueError(f"context bucket {c0} is not a multiple of the compress ratio {r}")
    out.append({"sig": sig_of(w0, c0 - 1, "compressedge"), "regime": "decode", "width": w0, "ctx": c0 - 1,
                "steps": steps, "seeds": [seed0 + 1000], "roles": ["correctness"], "boundary": "compress_edge",
                "residues": {str(r): (c0 - 1) % r for r in rs}})
    return out


TOPK_FILES = ("topk_out.py", "cases_sglang_topk.py")      # topk_out.FILES (tests assert it)


def topk_files(task):
    """{file: sha256} of the returned-top-k harness vendored in ``task`` (U3); {} when it holds none of them."""
    out = {}
    for f in TOPK_FILES:
        p = os.path.join(task, f)
        if os.path.isfile(p):
            with open(p, "rb") as fh:
                out[f] = hashlib.sha256(fh.read()).hexdigest()
    return out


def generate_prefix(task, *, steps=None, seed=0, tokens="text", weights_source="checkpoint",
                    compress_ratios=None):
    """The manifest of an ``input_source: prefix`` task (U10): contexts x widths, freeze_spec steps - 1 per run,
    the token source the prefix model is fed (``text``, the default, USER_DECISIONS D2 / D2b:
    prefix_live's built-in TEXT through the model's tokenizer as one continuous token stream, each sequence's history and
    decode tokens consecutive; its sha256 is recorded; ``random_ids``: a fixed prompt id range), no centered steps
    (inputs are the model's own),
    no facts needed (they are derived from this reference). ``compress_ratios``: add ``compress_cases``."""
    task = os.path.abspath(task)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    spec = _json(os.path.join(task, "freeze_spec.json"), {}) or {}
    contexts = [int(c) for c in meta.get("context_buckets") or spec.get("contexts") or []]
    widths = [int(w) for w in meta.get("widths") or spec.get("widths") or [1]]
    if not contexts:
        raise ValueError("no context buckets (meta.context_buckets / freeze_spec.contexts)")
    if tokens not in TOKEN_KINDS:
        raise ValueError(f"token source {tokens!r} not in {TOKEN_KINDS}")
    steps = int(steps if steps is not None else (int(spec["steps"]) - 1 if spec.get("steps") else DEFAULT_STEPS))
    if steps < MIN_STEPS:
        raise ValueError(f"{steps} steps per run: the sequence check needs at least {MIN_STEPS}")
    cases, k = [], 0
    for w in widths:
        for c in contexts:
            cases.append({"sig": sig_of(w, c), "regime": "decode", "width": w, "ctx": c, "steps": steps,
                          "seeds": [int(seed) + k], "roles": ["timing", "correctness"]})
            k += 1
    cases += compress_cases(contexts, widths, compress_ratios, steps, int(seed))
    weights = dict(meta["workload"]["weights"]) if (meta.get("workload") or {}).get("weights") else None
    tp = int(meta.get("tp") or 1)
    gen = {"script": "prefix_live.py", "version": None, "synth_ref": None}
    try:
        sys.path.insert(0, HERE) if HERE not in sys.path else None
        import prefix_live as PL
        import synth_ref as SR
        gen.update(version=PL.VERSION, synth_ref=SR.GENERATOR_VERSION)
    except Exception:  # noqa: BLE001
        pass
    fw = ((meta.get("framework") or {}).get("name")) or ((spec.get("framework") or {}).get("name")) \
        or ((meta.get("regime") or {}).get("framework")) or "vllm"
    if fw == "sglang":
        # the SGLang generator and the files the live reference is a function of: synth_ref's prefix cache key hashes
        # the manifest (but only the vLLM generator files), so their identity lives here (U11)
        try:
            sys.path.insert(0, HERE) if HERE not in sys.path else None
            import prefix_live_sglang as PLS
            src = task if os.path.isfile(os.path.join(task, PLS.SCRIPT)) else HERE
            gen["sglang"] = PLS.identity(src)
        except Exception as exc:  # noqa: BLE001
            gen["sglang"] = {"_error": repr(exc)}
        # U3: a task with the returned-top-k harness (its recorder makes the reference): the bytes of its files, so a
        # change of them changes synth_ref's cache key; absent for every other task (its manifest unchanged)
        topk = topk_files(task)
        if topk:
            gen["sglang_topk"] = topk
    if tokens == "random_ids":
        tok = {"kind": "random_ids", "lo": 1000, "hi": 30000}
    else:
        # text: the sha256 of prefix_live's built-in TEXT (the manifest sha is in the reference cache key); no silent
        # fallback when prefix_live cannot be loaded
        import importlib.util
        spec = importlib.util.spec_from_file_location("_um_prefix_live", os.path.join(HERE, "prefix_live.py"))
        PLm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(PLm)
        tok = PLm.text_source()
    deploy = [c for c in cases if "timing" in c["roles"]]
    workload = {"weighting": "observed" if weights else "uniform",
                "weights": weights or {c["sig"]: round(1.0 / len(deploy), 6) for c in deploy},
                "evidence": (meta.get("workload") or {}).get("evidence") or "uniform over the deployed buckets"}
    # K3: a KF pack's decode-only workload (freeze_plan from-kf) says how its weights were normalized and what it left
    # out; recorded only when present, so every other manifest is unchanged
    workload.update({k: v for k, v in (meta.get("workload") or {}).items()
                     if k in ("normalization", "excluded_step_types", "excluded_weight", "grid_override")})
    return {
        "schema": SCHEMA, "dims": list(DIMS), "seed": int(seed), "input_source": "prefix", "layer_cases": cases,
        "sequence": {"steps": SEQ_STEPS, "min_steps": MIN_STEPS, "from": deploy[0]["sig"]},
        "eager_per_sig": EAGER_PER_SIG,
        "inputs": {"tokens": tok, "layer_args": "the truncated model's own call of the layer (prefix layers 0..L-1)"},
        "kv": {"fill": "prefill", "writer": "the layer itself (prefill of the case's token history, every cache)",
               "block_table": "contiguous from position 0",
               "pages": "post_write (recorded after the native step's own KV write, as a capture)"},
        "weights_source": weights_source,
        "workload": workload,
        "multi_rank": {"tp": tp, "required_gpu_count": tp},
        "generator": gen,
    }


def problems(manifest, meta=None):
    """Why a manifest cannot drive a lite task ([] = valid): schema, every deployed (width, bucket) has a
    deployment case whose ctx satisfies the Freeze bucket rule (b <= ctx + 1 <= 1.1 b + 64, the step lands
    within the harness's slack of b + 1), runs long enough for eager / sequence, unique sigs and seeds."""
    out = []
    m = manifest or {}
    if m.get("schema") != SCHEMA:
        out.append(f"schema {m.get('schema')!r} != {SCHEMA!r}")
    cases = m.get("layer_cases") or []
    if not cases:
        out.append("no layer_cases")
    sigs = [c.get("sig") for c in cases]
    if len(set(sigs)) != len(sigs):
        out.append("duplicate case sigs")
    seeds = [s for c in cases for s in c.get("seeds") or []]
    if len(set(seeds)) != len(seeds):
        out.append("a seed is used by two cases")
    for c in cases:
        for k in ("sig", "regime", "width", "ctx", "steps", "seeds", "roles"):
            if c.get(k) in (None, [], ""):
                out.append(f"case {c.get('sig')}: no {k}")
        if c.get("regime") not in (None, "decode"):
            out.append(f"case {c.get('sig')}: regime {c.get('regime')!r} (only decode is generated)")
        if int(c.get("steps") or 0) < 1:
            out.append(f"case {c.get('sig')}: steps < 1")
    deploy = [c for c in cases if "timing" in (c.get("roles") or [])]
    if deploy and all(int(c.get("steps") or 0) < MIN_STEPS for c in deploy):
        out.append(f"no deployment case runs {MIN_STEPS}+ consecutive steps (the sequence check needs them)")
    meta = meta or {}
    for w in [int(x) for x in meta.get("widths") or []]:
        for b in [int(x) for x in meta.get("context_buckets") or []]:
            ok = [c for c in deploy if int(c.get("width") or 0) == w and b <= int(c["ctx"]) + 1 <= int(b * 1.1) + 64
                  and abs(int(c["ctx"]) - b) <= SLACK and int(c.get("steps") or 0) >= EAGER_PER_SIG]
            if not ok:
                out.append(f"no deployment case at width {w}, context bucket {b} (needs ctx within {SLACK} of {b} "
                           f"and {EAGER_PER_SIG}+ steps)")
    mr = m.get("multi_rank") or {}
    if meta.get("tp") and int(mr.get("tp") or 0) != int(meta["tp"]):
        out.append(f"multi_rank.tp {mr.get('tp')} != meta.tp {meta['tp']}")
    if m.get("input_source") != "prefix":
        out.append(f"input_source {m.get('input_source')!r}: this GEAK port runs input_source prefix only; use the "
                   "development tree (monokernel_workflow_ut-lite) for a server capture")
    if m.get("weights_source") not in PREFIX_WEIGHTS:
        out.append(f"weights_source {m.get('weights_source')!r} (prefix: {' | '.join(PREFIX_WEIGHTS)})")
    if ((m.get("inputs") or {}).get("tokens") or {}).get("kind") not in TOKEN_KINDS:
        out.append(f"inputs.tokens.kind {((m.get('inputs') or {}).get('tokens') or {}).get('kind')!r} "
                   f"({' | '.join(TOKEN_KINDS)})")
    tsrc = (m.get("inputs") or {}).get("tokens") or {}
    if tsrc.get("kind") == "text" and tsrc.get("order", "cycle") not in TEXT_ORDERS:
        # R2: absent = the pre-R2 cycle stream (prefix_live.token_ids), cycle_shuffle the default since
        out.append(f"inputs.tokens.order {tsrc.get('order')!r} ({' | '.join(TEXT_ORDERS)})")
    if any(c.get("centered_steps") for c in cases):
        out.append("centered_steps in a prefix manifest (its inputs are the model's own, never drawn)")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--task", required=True)
    g.add_argument("--steps", type=int)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--weights-source", default="checkpoint", choices=PREFIX_WEIGHTS)
    g.add_argument("--tokens", default="text", choices=TOKEN_KINDS,
                   help="the token source (text = the built-in text, the default; random_ids)")
    g.add_argument("--compress-ratios", default="", help="comma list of the layer's compress ratios (adds "
                   "the compress-edge case)")
    g.add_argument("--out")
    v = sub.add_parser("validate")
    v.add_argument("--task", required=True)
    v.add_argument("--manifest")
    s = sub.add_parser("sha")
    s.add_argument("--task", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "generate":
        m = generate_prefix(a.task, steps=a.steps, seed=a.seed, tokens=a.tokens, weights_source=a.weights_source,
                            compress_ratios=[int(x) for x in a.compress_ratios.split(",") if x.strip()])
        out = a.out or manifest_path(a.task)
        _write_json(out, m)
        p = problems(m, _json(os.path.join(a.task, "meta.json"), {}))
        print(json.dumps({"ok": not p, "out": out, "cases": [c["sig"] for c in m["layer_cases"]], "problems": p}))
        print(f"UT_MANIFEST: {'PASS' if not p else 'FAIL'} out={out}")
        return 0 if not p else 1
    if a.cmd == "validate":
        p = problems(load(a.task, a.manifest), _json(os.path.join(a.task, "meta.json"), {}))
        print(json.dumps({"ok": not p, "problems": p}, indent=1))
        print(f"UT_MANIFEST: {'PASS' if not p else 'FAIL'}")
        return 0 if not p else 1
    print(sha(load(a.task)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
