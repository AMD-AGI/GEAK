#!/usr/bin/env python3
# ported from: kernel_workflow/layer/scripts/freeze_layer.py:Freeze._prefix_capture:2885 @044c6464 (the cut and its
# pin: r1 -> prefix_live_sglang_r1.pruned_model(task_dir=), SGLang -> prefix_live_sglang.pruned_model, else
# prefix_live.pruned_model; facts/checkpoint.json = prefix_live.checkpoint_facts(sha=True)); changes: a standalone
# command over the task's hooks/ copies (OLD: inside the capture step). UNPINNED method tool.
"""Write ``<task>/facts/checkpoint.json`` (the pin of the pruned checkpoint) with the TASK's own generator, one
command for every framework, as OLD's capture did before it built the reference:

  MK_PRUNE_CACHE=/abs/prune_cache python3 -B layer/tools/checkpoint_fact.py --task T [--no-sha] [--check]

Picks the generator from the task: an SGLang r1 task (``meta.sgl_fix`` declared) ``hooks/prefix_live_sglang_r1.py``,
another SGLang task ``hooks/prefix_live_sglang.py``, a vLLM task ``hooks/prefix_live.py``; each cuts (or reuses) the
checkpoint with the task's ``hooks/prune_checkpoint.py`` (v1 or v2: ``tools/prune_select.py --task T --vendor``) under
``MK_PRUNE_CACHE``. CPU, inside the framework container (safetensors). The pin is in the live reference's cache key:
run it after deploy_meta.py and before the capture. ``--check``: write nothing, exit 1 when the existing pin differs
from the recomputed one (names both). A drafter task (a draft phase in its meta): the pin of its vehicle, the drafter
cut its own harness builds (``hooks/draft_harness_sglang.py`` ``vehicle``, ``drafter_facts``).
"""
import argparse
import contextlib
import importlib.util
import json
import os
import sys


def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def generator(task, meta):
    fw = (meta.get("regime") or {}).get("framework") or (meta.get("framework") or {}).get("name") or "vllm"
    r1 = isinstance(meta.get("sgl_fix"), dict) and meta["sgl_fix"].get("generation") == "r1"
    if fw == "sglang" and r1:
        return "prefix_live_sglang_r1.py"
    return "prefix_live_sglang.py" if fw == "sglang" else "prefix_live.py"


def facts(task, sha=True):
    """(facts/checkpoint.json body, generator file)."""
    task = os.path.abspath(task)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    hooks = os.path.join(task, "hooks")
    gen = generator(task, meta)
    sel = _load("_cf_prune_select", os.path.join(os.path.dirname(os.path.abspath(__file__)), "prune_select.py"))
    if sel.is_drafter(meta):
        return drafter_facts(task, meta, hooks, sha), DRAFT_GEN
    for f in (gen, "prefix_live.py", "prune_checkpoint.py"):
        if not os.path.isfile(os.path.join(hooks, f)):
            raise SystemExit(f"CHECKPOINT_FACT: REFUSED {hooks}/{f} missing (copy the hooks/ package; "
                             "tools/prune_select.py --task T --vendor)")
    if not os.environ.get("MK_PRUNE_CACHE"):
        raise SystemExit("CHECKPOINT_FACT: REFUSED MK_PRUNE_CACHE is not set (the workspace-owned prune cache)")
    with contextlib.redirect_stdout(sys.stderr):        # the pruner's progress never mixes with the result
        if gen == "prefix_live_sglang_r1.py":
            g = _load("_cf_prefix_live_sglang_r1", os.path.join(hooks, gen))
            model_dir, k = g.pruned_model(meta, build=True, task_dir=task)
        else:
            g = _load("_cf_" + gen[:-3], os.path.join(hooks, gen))
            model_dir, k = g.pruned_model(meta, build=True)
        PL = _load("_cf_prefix_live", os.path.join(hooks, "prefix_live.py"))
        return PL.checkpoint_facts(meta, model_dir, k, sha=sha), gen


DRAFT_GEN = "draft_harness_sglang.py"      # the drafter harness whose vehicle() is the drafter cut


def drafter_facts(task, meta, hooks, sha=True):
    """facts/checkpoint.json of a DRAFTER task: the pin of its vehicle, the drafter cut the task's own harness
    builds (``hooks/draft_harness_sglang.py`` ``vehicle``: ``prune_checkpoint.prune(..., draft=True)``, P =
    ``draft_keep``), in ``prefix_live.checkpoint_facts``' form (keep_layers = P) plus ``draft_layer`` {src, dst}."""
    for f in (DRAFT_GEN, "prefix_live.py", "prune_checkpoint.py"):
        if not os.path.isfile(os.path.join(hooks, f)):
            raise SystemExit(f"CHECKPOINT_FACT: REFUSED {hooks}/{f} missing (a drafter task's hooks/: "
                             "tools/vendor_hooks.py --fw sglang --task T; tools/prune_select.py --task T --vendor)")
    cache = os.environ.get("MK_PRUNE_CACHE")
    if not cache:
        raise SystemExit("CHECKPOINT_FACT: REFUSED MK_PRUNE_CACHE is not set (the workspace-owned prune cache)")
    with contextlib.redirect_stdout(sys.stderr):
        hm = _load("_cf_draft_harness", os.path.join(hooks, DRAFT_GEN))
        info = hm.vehicle(meta, cache)
        PL = _load("_cf_prefix_live", os.path.join(hooks, "prefix_live.py"))
        body = PL.checkpoint_facts(meta, info["model_dir"], int(info["num_hidden_layers"]), sha=sha)
    body["draft_layer"] = {"src": int(info["draft_layer"]["src"]), "dst": int(info["draft_layer"]["dst"])}
    return body


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--no-sha", action="store_true", help="do not hash the shards (a quick look; never the pin)")
    ap.add_argument("--check", action="store_true", help="compare with the existing pin, write nothing")
    a = ap.parse_args(argv)
    task = os.path.abspath(a.task)
    out = os.path.join(task, "facts", "checkpoint.json")
    got, gen = facts(task, sha=not a.no_sha)
    old = _json(out)
    if a.check:
        if old != got:
            diff = sorted(k for k in set(old or {}) | set(got) if (old or {}).get(k) != got.get(k))
            print(f"CHECKPOINT_FACT: DIFFERS {out} on {diff}: pinned "
                  f"{json.dumps({k: (old or {}).get(k) for k in diff})[:400]} vs recomputed "
                  f"{json.dumps({k: got.get(k) for k in diff})[:400]}")
            return 1
        print(f"CHECKPOINT_FACT: SAME {got['pruned_name']}")
        return 0
    if a.no_sha:
        print(json.dumps(got, indent=1))
        return 0
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".tmp", "w") as fh:
        json.dump(got, fh, indent=1)
    os.replace(out + ".tmp", out)
    note = "" if old in (None, got) else " (REPLACED a different pin: the reference cache key changed; capture again)"
    print(f"CHECKPOINT_FACT: {out} {got['pruned_name']} prune_version={got['prune_version']} via hooks/{gen}{note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
