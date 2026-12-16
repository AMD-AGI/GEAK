#!/usr/bin/env python3
"""Cut a HF safetensors checkpoint down to its first K decoder layers, so the truncated model (prefix_live) loads in
about a minute instead of loading the whole model.

A decoder layer's real inputs at index i depend only on the embeddings and layers 0..i-1, so a model
truncated to ``num_hidden_layers = i + 1`` produces the same inputs, outputs and KV pages for layer i
as the full model (the tokens it generates differ, which the layer's recording does not use), as long as
the truncated model still holds every layer kind (``keep_for_layer``): a hybrid model's KV layout
depends on them. Expert-
parallel checkpoints spread every layer over every shard, so the cut is per tensor, not per file.

    prune_checkpoint.py --model DIR --keep-layers K [--cache-dir DIR] [--keep-mtp]

Prints one JSON line {"model_dir", "num_hidden_layers", "nbytes", "tensors", "cached"}. The result is
cached under ``--cache-dir`` keyed by the source index + config + K: it is derived from the model
only, never from a run, so reusing it is always safe. Everything that is not a safetensors file
(tokenizer, remote code, assets) is symlinked; ``config.json`` gets ``num_hidden_layers = K`` and
every per-layer list of the old length truncated to K.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import sys
import time

VERSION = 1
INDEX = "model.safetensors.index.json"
# Decoder-layer keys: "model.layers.N." / "language_model.layers.N." anywhere, or a top-level "layers.N."
# (checkpoints whose keys carry no "model." prefix, e.g. DeepSeek-V4: the model maps "layers." to
# "model.layers."). Encoders ("audio_encoder.<...>.layers.N.", "visual.blocks.N.") never match.
_LAYER_RE = re.compile(r"(?:(?:^|\.)(?:model|language_model)\.|^)layers\.(\d+)\.")
_MTP_RE = re.compile(r"(?:^|\.)mtp\.")
_CONFIG_SUBKEYS = ("text_config", "language_config", "llm_config")


def decoder_layer(name):
    """Decoder-layer index of a checkpoint key, or None for embeddings, heads, encoders, MTP."""
    if _MTP_RE.search(name):
        return None
    m = _LAYER_RE.search(name)
    return int(m.group(1)) if m else None


def keep_key(name, k, keep_mtp=False):
    if _MTP_RE.search(name):
        return keep_mtp
    i = decoder_layer(name)
    return i is None or i < k


def _per_layer_len(d, n):
    """Lengths a per-decoder-layer list of config dict ``d`` can have: n, or n plus the MTP layers
    appended after the decoder layers (``num_nextn_predict_layers``)."""
    extra = d.get("num_nextn_predict_layers")
    return {n} | ({n + extra} if isinstance(extra, int) and extra > 0 else set())


def prune_config(cfg, k):
    """Copy of ``cfg`` with num_hidden_layers = k and every per-layer list truncated to k."""
    cfg = json.loads(json.dumps(cfg))

    def cut(d):
        n = d.get("num_hidden_layers")
        if not isinstance(n, int):
            return False
        if k > n:
            raise ValueError(f"keep_layers {k} > num_hidden_layers {n}")
        for key, v in list(d.items()):
            if isinstance(v, list) and len(v) in _per_layer_len(d, n):
                d[key] = v[:k] + v[n:]   # the MTP layers' entries stay after the kept decoder layers
        d["num_hidden_layers"] = k
        return True

    hit = cut(cfg)
    for sub in _CONFIG_SUBKEYS:
        if isinstance(cfg.get(sub), dict):
            hit = cut(cfg[sub]) or hit
    if not hit:
        raise ValueError("config has no integer num_hidden_layers")
    return cfg


def keep_for_layer(cfg, layer):
    """Smallest K > ``layer + 1`` (at most the model's layer count) whose layers 0..K-1 hold every value of every
    per-layer config list.

    A hybrid model sizes each layer's KV pages from all the attention kinds it holds (e.g. full
    attention gets block 32 next to sliding-window layers, 16 alone), so ``layer + 1`` layers are not
    enough when the kinds after ``layer`` are missing. Lists with a distinct value per layer are not
    layer kinds and are ignored."""
    k = layer + 1
    for d in [cfg] + [cfg[s] for s in _CONFIG_SUBKEYS if isinstance(cfg.get(s), dict)]:
        n = d.get("num_hidden_layers")
        if not isinstance(n, int):
            continue
        for v in d.values():
            if not isinstance(v, list) or len(v) not in _per_layer_len(d, n):
                continue
            v = v[:n]
            vals = [json.dumps(x, sort_keys=True) for x in v]
            if len(set(vals)) == n:
                continue
            for val in set(vals):
                k = max(k, vals.index(val) + 1)
        # keep one layer past ``layer`` (when the model has one) so ``layer`` is not the truncated
        # model's LAST decoder layer: a decoder layer may branch on ``layer_idx == num_hidden_layers - 1`` (GLM-5.3's
        # mHC layer then runs its final hc_post + hc_contract and returns (x, None, None, None) instead of deferring
        # hc_post to the next layer), so ``layer + 1`` layers would record another code path than the served layer's.
        # The prefix vehicle stops at layer ``layer + 1``'s forward pre-hook; that layer never runs.
        k = max(k, min(layer + 2, n))
    return k


def cache_key(model, k, keep_mtp):
    h = hashlib.sha256()
    for name in (INDEX, "config.json"):
        with open(os.path.join(model, name), "rb") as fh:
            h.update(fh.read())
    h.update(f"k={k};mtp={int(keep_mtp)};v={VERSION}".encode())
    return h.hexdigest()[:12]


def _plan(model, weight_map, k, keep_mtp, chunk_bytes):
    from safetensors import safe_open
    by_file = {}
    for name, f in weight_map.items():
        if keep_key(name, k, keep_mtp):
            by_file.setdefault(f, []).append(name)
    items, meta = [], None
    for f in sorted(by_file):
        with safe_open(os.path.join(model, f), framework="pt") as s:
            meta = meta if meta is not None else (s.metadata() or {"format": "pt"})
            for name in sorted(by_file[f]):
                sl = s.get_slice(name)
                n = 1
                for d in sl.get_shape():
                    n *= int(d)
                items.append((f, name, n))
    chunks, cur, size = [], [], 0
    for f, name, n in items:
        if cur and size + n > chunk_bytes:
            chunks.append(cur)
            cur, size = [], 0
        cur.append((f, name))
        size += n
    if cur:
        chunks.append(cur)
    return chunks, meta


def build(model, out, k, *, keep_mtp=False, chunk_bytes=4 << 30, log=sys.stderr):
    from safetensors import safe_open
    from safetensors.torch import save_file
    with open(os.path.join(model, INDEX)) as fh:
        index = json.load(fh)
    with open(os.path.join(model, "config.json")) as fh:
        cfg = json.load(fh)
    os.makedirs(out)
    with open(os.path.join(out, "config.json"), "w") as fh:
        json.dump(prune_config(cfg, k), fh, indent=2)
    for entry in os.listdir(model):
        if entry in ("config.json", INDEX) or entry.endswith(".safetensors"):
            continue
        os.symlink(os.path.join(os.path.abspath(model), entry), os.path.join(out, entry))
    layers = {decoder_layer(nm) for nm in index["weight_map"]} - {None}
    if not layers or max(layers) < k:
        # Nothing to drop: the key layout is not recognised (or k covers every layer); copying the
        # whole checkpoint under a config of k layers would only fail at load time.
        shutil.rmtree(out, ignore_errors=True)
        raise ValueError(f"prune to {k} layers: the checkpoint keys show decoder layers "
                         f"{sorted(layers)[:3]}..{sorted(layers)[-1:] if layers else []}; no key of layer >= {k} "
                         "matched the decoder-layer pattern")
    chunks, meta = _plan(model, index["weight_map"], k, keep_mtp, chunk_bytes)
    weight_map, total, t0 = {}, 0, time.time()
    for ci, chunk in enumerate(chunks):
        fname = f"model-{ci + 1:05d}-of-{len(chunks):05d}.safetensors"
        tensors, by_src = {}, {}
        for f, name in chunk:
            by_src.setdefault(f, []).append(name)
        for f, names in by_src.items():
            with safe_open(os.path.join(model, f), framework="pt") as s:
                for name in names:
                    tensors[name] = s.get_tensor(name)
        save_file(tensors, os.path.join(out, fname), metadata=meta)
        for name, t in tensors.items():
            weight_map[name] = fname
            total += t.numel() * t.element_size()
        log.write(f"[prune] {fname}: {len(tensors)} tensors, {total / 2**30:.1f} GiB so far, "
                  f"{time.time() - t0:.0f}s\n")
    new_meta = dict(index.get("metadata") or {})
    new_meta["total_size"] = total
    with open(os.path.join(out, INDEX), "w") as fh:
        json.dump({"metadata": new_meta, "weight_map": weight_map}, fh, indent=1)
    return {"nbytes": total, "tensors": len(weight_map)}


def prune(model, k, cache_dir, *, keep_mtp=False, log=sys.stderr):
    model, cache_dir = os.path.abspath(model), os.path.abspath(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    name = f"{os.path.basename(model.rstrip('/'))}_L{k}_{cache_key(model, k, keep_mtp)}"
    out = os.path.join(cache_dir, name)
    done = os.path.join(out, ".prune_done.json")
    with open(os.path.join(cache_dir, f".{name}.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.exists(done):
            with open(done) as fh:
                info = json.load(fh)
            info.update(model_dir=out, cached=True)
            return info
        tmp = f"{out}.tmp-{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            stats = build(model, tmp, k, keep_mtp=keep_mtp, log=log)
            info = {"model_dir": out, "source": model, "num_hidden_layers": k, **stats}
            with open(os.path.join(tmp, ".prune_done.json"), "w") as fh:
                json.dump(info, fh)
            shutil.rmtree(out, ignore_errors=True)
            os.rename(tmp, out)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
    info["cached"] = False
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--keep-layers", type=int, required=True, help="K: keep decoder layers 0..K-1")
    ap.add_argument("--cache-dir", default=os.environ.get("MK_PRUNE_CACHE", os.path.expanduser("~/.cache/mk_pruned")))
    ap.add_argument("--keep-mtp", action="store_true")
    a = ap.parse_args(argv)
    print(json.dumps(prune(a.model, a.keep_layers, a.cache_dir, keep_mtp=a.keep_mtp)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
