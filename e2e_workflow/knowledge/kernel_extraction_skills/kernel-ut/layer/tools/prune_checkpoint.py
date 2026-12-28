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

Drafter vehicle (``--draft-vehicle``, ``prune(..., draft=True)``): the target's decoder layers 0..P-1 (they produce the
hidden state h the draft layer consumes) plus the checkpoint's ONE draft (NextN / MTP) layer, renamed from index
``num_hidden_layers`` to index P, because a NextN loader reads the draft weights from layer ``num_hidden_layers``
(``draft_layer`` reads which layer that is from the config and the keys, never from a name). ``config.json`` gets
``num_hidden_layers = P`` and the per-layer lists cut as above (the draft layer's entries stay after the P kept ones);
names of layers in the config (e.g. quantization exclude lists / per-module specs) are renamed the same way (the
draft layer's to P; those of the dropped target layers P..n-1 removed). Embedding, final norm and LM head stay. It
refuses (``DraftError``) what it cannot determine: not exactly one draft layer, missing layers, draft entry tensors
(``DRAFT_ONLY``) absent or on a target layer, ``mtp.*`` keys, a layer-name pattern in the config, P below
``draft_keep(cfg)`` or P >= ``num_hidden_layers``. Its cache key differs from every target cut's (``draft=1``); the
result JSON adds ``"draft_layer": {"src", "dst"}``. Every ``draft=False`` call is unchanged (same key, same bytes).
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
# Drafter vehicle: the entry tensors (first name component after ``layers.N.``) only a NextN / MTP draft layer carries.
DRAFT_ONLY = ("eh_proj", "enorm", "hnorm")
# Draft-count config keys other than num_nextn_predict_layers (prune_v2 / DS-I4): a draft layout this cut refuses.
_DRAFT_OTHER_KEYS = ("num_mtp_layers", "mtp_num_hidden_layers", "num_mtp_modules", "dspark_target_layer_ids")
# A layer's name inside config.json ("model.layers.N" / "model.layers.N.mlp.gate" / "layers.N.<...>").
_CFG_LAYER_RE = re.compile(r"(?:(?:^|\.)(?:model|language_model)\.|^)layers\.(\d+)(?=\.|$)")
_PATTERN_CHARS = set("*?[]()|+{}\\")


class DraftError(ValueError):
    """The drafter vehicle cannot be cut unambiguously from this checkpoint / config."""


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


def cache_key(model, k, keep_mtp, draft=False):
    h = hashlib.sha256()
    for name in (INDEX, "config.json"):
        with open(os.path.join(model, name), "rb") as fh:
            h.update(fh.read())
    h.update(f"k={k};mtp={int(keep_mtp)};v={VERSION}".encode())
    if draft:
        h.update(b";draft=1")
    return h.hexdigest()[:12]


def draft_keep(cfg):
    """Smallest P a drafter vehicle may keep: ``keep_for_layer(cfg, 0)`` (layers 0..P-1 hold every per-layer kind, so
    the target prefix sizes its KV / indexer pools as the full model does; at least 2 when the model has 2 layers)."""
    return keep_for_layer(cfg, 0)


def _holders(cfg):
    return [cfg] + [cfg[s] for s in _CONFIG_SUBKEYS if isinstance(cfg.get(s), dict)]


def _component(name):
    """The first name component after ``layers.N.`` of a decoder-layer key."""
    return name[_LAYER_RE.search(name).end():].split(".", 1)[0]


def draft_layer(cfg, weight_map):
    """``(src, n)``: the index of the checkpoint's one draft layer and the target's layer count, read from the config
    (``num_hidden_layers``, ``num_nextn_predict_layers`` = 1) and checked against the keys (layers 0..n-1 and exactly
    one more, n, which carries every ``DRAFT_ONLY`` tensor; no target layer carries one). DraftError otherwise."""
    hs = [d for d in _holders(cfg) if isinstance(d.get("num_hidden_layers"), int)]
    if not hs:
        raise DraftError("draft vehicle: config has no integer num_hidden_layers")
    ns = sorted({d["num_hidden_layers"] for d in hs})
    if len(ns) != 1:
        raise DraftError(f"draft vehicle: the config holders disagree on num_hidden_layers {ns}")
    n = ns[0]
    other = sorted({key for d in hs for key in _DRAFT_OTHER_KEYS if d.get(key)})
    if other:
        raise DraftError(f"draft vehicle: the config declares draft layers by {other}, a draft layout this cut does "
                         "not understand (it cuts num_nextn_predict_layers = 1 checkpoints)")
    counts = [d.get("num_nextn_predict_layers") for d in hs if "num_nextn_predict_layers" in d]
    if not counts or any(c != 1 or isinstance(c, bool) for c in counts):
        raise DraftError(f"draft vehicle: num_nextn_predict_layers is {counts or 'absent'}; the cut needs exactly one "
                         "draft layer (num_nextn_predict_layers = 1)")
    mtp = sorted(nm for nm in weight_map if _MTP_RE.search(nm))
    if mtp:
        raise DraftError(f"draft vehicle: the checkpoint holds mtp.* keys ({mtp[:2]}, {len(mtp)} in all); this cut "
                         "understands only the draft layer stored as decoder layer num_hidden_layers")
    by_layer = {}
    for nm in weight_map:
        i = decoder_layer(nm)
        if i is not None:
            by_layer.setdefault(i, []).append(nm)
    beyond = sorted(i for i in by_layer if i >= n)
    if beyond != [n]:
        raise DraftError(f"draft vehicle: layers beyond the {n} target layers in the keys: {beyond[:4]} (needs "
                         f"exactly layer {n}: 0 or more than 1 draft layer, or another index)")
    missing = sorted(set(range(n)) - set(by_layer))
    if missing:
        raise DraftError(f"draft vehicle: target layers {missing[:4]} have no key ({len(missing)} missing)")
    have = {_component(nm) for nm in by_layer[n]}
    lack = [c for c in DRAFT_ONLY if c not in have]
    if lack:
        raise DraftError(f"draft vehicle: layer {n} lacks the draft entry tensors {lack} (has {sorted(have)[:8]}); "
                         "it is not a draft layer this cut understands")
    stray = sorted(i for i in range(n) if any(_component(nm) in DRAFT_ONLY for nm in by_layer[i]))
    if stray:
        raise DraftError(f"draft vehicle: target layers {stray[:4]} carry draft entry tensors {list(DRAFT_ONLY)}; "
                         "the key layout is not understood")
    return n, n


def _check_draft_k(cfg, k, n):
    need = max(draft_keep(cfg), 2)
    if not isinstance(k, int) or isinstance(k, bool) or not need <= k < n:
        raise DraftError(f"draft vehicle: P = {k!r} outside [{need}, {n}): below {need} a per-layer kind would be "
                         "missing from the target prefix (draft_keep), or a NextN loader would read layer 0 as the "
                         f"draft layer (P = 1); P >= num_hidden_layers {n} keeps no draft layer to rename")


def _rename_layer(name, dst):
    m = _LAYER_RE.search(name)
    return name[:m.start(1)] + str(dst) + name[m.end(1):]


def draft_names(weight_map, k, src):
    """``{source key: vehicle key}`` of the drafter vehicle: every non-layer key, layers < k, layer ``src`` -> k."""
    out = {}
    for name in weight_map:
        i = decoder_layer(name)
        if _MTP_RE.search(name):
            continue
        if i is None or i < k:
            out[name] = name
        elif i == src:
            out[name] = _rename_layer(name, k)
    if len(set(out.values())) != len(out):
        raise DraftError("draft vehicle: renaming the draft layer collides with a kept key")
    return out


def _draft_cfg_name(s, k, src, n):
    """A config string naming a layer, mapped for the vehicle: itself (no layer / a kept target layer), renamed (the
    draft layer), or None (a dropped target layer). DraftError for a pattern or an unknown layer."""
    if "layers" in s and (s.startswith("re:") or _PATTERN_CHARS & set(s)):
        raise DraftError(f"draft vehicle: config string {s!r} is a layer-name pattern; renaming the draft layer "
                         "under it is not understood")
    ms = list(_CFG_LAYER_RE.finditer(s))
    if not ms:
        return s
    if len(ms) > 1:
        raise DraftError(f"draft vehicle: config string {s!r} names more than one layer")
    i = int(ms[0].group(1))
    if i < k:
        return s
    if i == src:
        return s[:ms[0].start(1)] + str(k) + s[ms[0].end(1):]
    if i < n:
        return None
    raise DraftError(f"draft vehicle: config string {s!r} names layer {i}, neither a target layer nor the draft "
                     f"layer {src}")


def draft_config(cfg, k, src, n):
    """``prune_config(cfg, k)`` with every layer name in the config (dict keys, list items, string values, any depth)
    mapped by ``_draft_cfg_name``: the draft layer's to k, the dropped target layers' removed. Only a list item that
    names a dropped layer is removed; every other item (JSON null included) keeps its list position (kfix m1)."""
    drop = object()             # a dropped layer's list item (never a config value: null stays null)

    def walk(x):
        if isinstance(x, dict):
            out = {}
            for key, v in x.items():
                nk = _draft_cfg_name(key, k, src, n)
                if nk is None:          # a dropped target layer's entry
                    continue
                if nk in out:
                    raise DraftError(f"draft vehicle: config key {key!r} -> {nk!r} collides")
                if isinstance(v, str) and _draft_cfg_name(v, k, src, n) is None:
                    raise DraftError(f"draft vehicle: config value {key!r} = {v!r} names a dropped layer")
                out[nk] = walk(v)
            return out
        if isinstance(x, list):
            return [w for w in (walk(v) for v in x) if w is not drop]
        if isinstance(x, str):
            nx = _draft_cfg_name(x, k, src, n)
            return drop if nx is None else nx
        return x

    return walk(prune_config(cfg, k))


def _plan(model, weight_map, k, keep_mtp, chunk_bytes, names=None):
    from safetensors import safe_open
    by_file = {}
    for name, f in weight_map.items():
        if (name in names) if names is not None else keep_key(name, k, keep_mtp):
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


def draft_plan(cfg, weight_map, k):
    """Everything the drafter vehicle of P = ``k`` is, without reading a tensor: ``{"src", "dst", "n", "names",
    "config"}`` (``names``: source key -> vehicle key). DraftError when it cannot be determined."""
    src, n = draft_layer(cfg, weight_map)
    _check_draft_k(cfg, k, n)
    return {"src": src, "dst": k, "n": n, "names": draft_names(weight_map, k, src),
            "config": draft_config(cfg, k, src, n)}


def build(model, out, k, *, keep_mtp=False, draft=False, chunk_bytes=4 << 30, log=sys.stderr):
    from safetensors import safe_open
    from safetensors.torch import save_file
    with open(os.path.join(model, INDEX)) as fh:
        index = json.load(fh)
    with open(os.path.join(model, "config.json")) as fh:
        cfg = json.load(fh)
    plan = None
    if draft:
        if keep_mtp:
            raise DraftError("draft vehicle: keep_mtp and draft exclude each other")
        plan = draft_plan(cfg, index["weight_map"], k)
    os.makedirs(out)
    with open(os.path.join(out, "config.json"), "w") as fh:
        json.dump(plan["config"] if plan else prune_config(cfg, k), fh, indent=2)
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
    rename = plan["names"] if plan else None
    chunks, meta = _plan(model, index["weight_map"], k, keep_mtp, chunk_bytes, rename)
    weight_map, total, t0 = {}, 0, time.time()
    for ci, chunk in enumerate(chunks):
        fname = f"model-{ci + 1:05d}-of-{len(chunks):05d}.safetensors"
        tensors, by_src = {}, {}
        for f, name in chunk:
            by_src.setdefault(f, []).append(name)
        for f, names in by_src.items():
            with safe_open(os.path.join(model, f), framework="pt") as s:
                for name in names:
                    tensors[rename[name] if rename else name] = s.get_tensor(name)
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
    stats = {"nbytes": total, "tensors": len(weight_map)}
    if plan:
        stats["draft_layer"] = {"src": plan["src"], "dst": k}
    return stats


def prune(model, k, cache_dir, *, keep_mtp=False, draft=False, log=sys.stderr):
    model, cache_dir = os.path.abspath(model), os.path.abspath(cache_dir)
    if draft:       # refuse before anything is created (draft_plan reads only the index and the config)
        if keep_mtp:
            raise DraftError("draft vehicle: keep_mtp and draft exclude each other")
        with open(os.path.join(model, INDEX)) as fh, open(os.path.join(model, "config.json")) as fc:
            draft_plan(json.load(fc), json.load(fh)["weight_map"], k)
    os.makedirs(cache_dir, exist_ok=True)
    tag = "_draft" if draft else ""
    name = f"{os.path.basename(model.rstrip('/'))}_L{k}{tag}_{cache_key(model, k, keep_mtp, draft)}"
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
            stats = build(model, tmp, k, keep_mtp=keep_mtp, draft=draft, log=log)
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
    ap.add_argument("--draft-vehicle", action="store_true",
                    help="drafter vehicle: layers 0..K-1 + the draft layer renamed to K (num_hidden_layers = K)")
    a = ap.parse_args(argv)
    print(json.dumps(prune(a.model, a.keep_layers, a.cache_dir, keep_mtp=a.keep_mtp, draft=a.draft_vehicle)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
