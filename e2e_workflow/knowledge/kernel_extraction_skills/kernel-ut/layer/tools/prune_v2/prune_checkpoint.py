#!/usr/bin/env python3
"""Cut a HF safetensors checkpoint down to its first K decoder layers, so the truncated model (prefix_live) loads in
about a minute instead of loading the whole model. Version 2 of ``scripts/prune_checkpoint.py``.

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

Why a v2 (a task vendors this file under the name ``prune_checkpoint.py``: the frozen ``prefix_live.py`` /
``prefix_live_sglang.py`` load the cut BY NAME from the task dir, so every path that prunes or resolves the pruned dir of
a v2 task -- capture, the rank processes' ``cases.py``, the fetch-weights workers, verify_freeze, the task's own
``checkpoint`` CLI -- runs this code without any frozen file changing; ``task_scaffold`` vendors it only when
``prune_select`` finds that it changes something for the task, ``freeze_spec.prune == "v2"``):

* MM-I11: v1 truncates only lists that are DIRECT values of a config holder (the top-level config and its
  ``text_config`` / ``language_config`` / ``llm_config``). MiniMax-M3 keeps two per-layer lists one level deeper
  (``text_config.sparse_attention_config.sparse_attention_freq`` / ``sparse_disable_index_value``, 60 entries); the
  v1 cut leaves them at 60 next to ``num_hidden_layers = K`` and transformers >= 5.24
  (``models/minimax_m3_vl/configuration_minimax_m3_vl.py:140-145`` derives ``layer_types`` from
  ``sparse_attention_freq``; the ``validate_layer_type`` validator) refuses the pruned config. v2 also truncates
  nested per-layer KIND lists (``_nested_kind_lists``) and covers their kinds in ``keep_for_layer``.
* DS-I4: a per-layer list may carry one entry per draft layer after the decoder layers' and the draft count is not
  always ``num_nextn_predict_layers`` (DeepSeek-V4-Pro-0813: ``compress_ratios`` 64 = 61 + 3 =
  ``len(dspark_target_layer_ids)``). ``keep_for_layer`` counts the kinds of such lists over ``v[:n]`` (only ever raises
  K); ``prune_config`` leaves them as v1 does (a 64-entry list is what every framework has run).
* DS-I3 / MM-I8: ``prune`` replaces a symlink at the cache path whose target holds no ``.prune_done.json``
  (dangling: v1 rebuilt, then ``os.rename`` onto the link raised ``NotADirectoryError``), and reuses a cached dir only
  when its ``config.json`` is what this code writes.

Byte-identity: where nothing nested is cut, ``prune_config`` returns v1's dict, ``cache_key`` returns v1's key (same
pruned dir name, shared with v1 tasks) and ``build`` writes v1's bytes. ``_prune_config_v1`` / ``_keep_for_layer_v1``
/ ``_cache_key_v1`` are v1's functions verbatim (tests/test_prune_v2.py compares their source with
``scripts/prune_checkpoint.py``). Once a task holds this file its bytes are frozen too
(tests/test_prune_v2_bytes.py); a further change is a ``prune_v3/``.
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

VERSION = 2
# The literal of v1's cache-key formula (``_cache_key_v1``): a config v2 cuts exactly as v1 keeps v1's name.
_V1_KEY_VERSION = 1
INDEX = "model.safetensors.index.json"
DONE = ".prune_done.json"
# Decoder-layer keys: "model.layers.N." / "language_model.layers.N." anywhere, or a top-level "layers.N."
# (checkpoints whose keys carry no "model." prefix, e.g. DeepSeek-V4: the model maps "layers." to
# "model.layers."). Encoders ("audio_encoder.<...>.layers.N.", "visual.blocks.N.") never match.
_LAYER_RE = re.compile(r"(?:(?:^|\.)(?:model|language_model)\.|^)layers\.(\d+)\.")
_MTP_RE = re.compile(r"(?:^|\.)mtp\.")
_CONFIG_SUBKEYS = ("text_config", "language_config", "llm_config")
# Nested dicts never searched for per-layer lists: quantization (module-name lists in arbitrary order, e.g. MiMo's
# lexicographically sorted ``ignored_layers``), encoders / towers (their own layer stacks), rope parameters
# (``mrope_section`` and friends are per-frequency-band, not per layer). A nested dict with its own integer
# ``num_hidden_layers`` is another stack and is skipped as well.
NO_DESCEND = ("quantization_config", "vision_config", "audio_config", "speech_config", "encoder_config",
              "vision_tower", "rope_scaling", "rope_parameters")
SCALAR = (int, float, bool, str, type(None))
# Config keys that count the draft (MTP / NextN / DSpark) layers whose entries a per-layer list may carry after the
# decoder layers' (DS-I4; freeze_plan.draft_layer_counts uses the same rule): integers, and lists whose length is
# the count (DSpark: one stage per target layer id, sglang deepseek_v4_dspark num_stages =
# len(dspark_target_layer_ids)).
_DRAFT_COUNT_KEYS = ("num_nextn_predict_layers", "num_mtp_layers", "mtp_num_hidden_layers", "num_mtp_modules")
_DRAFT_LIST_KEYS = ("dspark_target_layer_ids",)


class PruneError(RuntimeError):
    pass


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


def draft_layer_counts(d):
    """The draft-layer counts config dict ``d`` declares (DS-I4): every positive integer (not bool) of
    ``_DRAFT_COUNT_KEYS``, and the length of every non-empty list of ``_DRAFT_LIST_KEYS``."""
    out = set()
    for key in _DRAFT_COUNT_KEYS:
        v = d.get(key)
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            out.add(v)
    for key in _DRAFT_LIST_KEYS:
        v = d.get(key)
        if isinstance(v, list) and v:
            out.add(len(v))
    return out


def per_layer_lens(d, n):
    """Lengths a per-decoder-layer list of holder ``d`` can have (DS-I4): n, or n plus one of
    ``draft_layer_counts(d)``. A superset of v1's ``_per_layer_len``."""
    return {n} | {n + c for c in draft_layer_counts(d)}


def _holders(cfg):
    """The config dicts that carry a decoder stack's ``num_hidden_layers``: the config and its ``_CONFIG_SUBKEYS``."""
    return [cfg] + [cfg[s] for s in _CONFIG_SUBKEYS if isinstance(cfg.get(s), dict)]


def _kind_list(v):
    """A list of per-layer KINDS: scalar entries, and not a list of distinct strings (module names, e.g. quantization
    exclusion lists, which name layers instead of describing them and are in no layer order)."""
    return all(isinstance(x, SCALAR) for x in v) and \
        not (all(isinstance(x, str) for x in v) and len(set(v)) == len(v))


def _nested_dicts(d):
    """Every dict nested (any depth) under holder ``d``, but not a sub-holder (``_CONFIG_SUBKEYS``), a ``NO_DESCEND``
    key or a dict with its own integer ``num_hidden_layers`` (and nothing below those)."""
    out = []

    def walk(x):
        for key, v in x.items():
            if not isinstance(v, dict) or key in _CONFIG_SUBKEYS or key in NO_DESCEND \
                    or isinstance(v.get("num_hidden_layers"), int):
                continue
            out.append(v)
            walk(v)

    walk(d)
    return out


def _nested_kind_lists(d, n):
    """``(dict, key)`` of every nested per-layer kind list of holder ``d`` (n decoder layers): in a ``_nested_dicts``
    dict, of a v1 per-layer length (n, n + num_nextn_predict_layers) and a ``_kind_list``."""
    lens = _per_layer_len(d, n)
    return [(nd, key) for nd in _nested_dicts(d) for key, v in nd.items()
            if isinstance(v, list) and len(v) in lens and _kind_list(v)]


def _prune_config_v1(cfg, k):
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


def prune_config(cfg, k):
    """Copy of ``cfg`` with num_hidden_layers = k and every per-layer list truncated to k: v1's cut (the lists that
    are direct values of a holder), then every nested per-layer kind list of each holder (``_nested_kind_lists``, MM-I11)
    the same way (the MTP layers' entries stay after the kept decoder layers). Lists of a length only
    ``draft_layer_counts`` explains (DS-I4) stay whole, as in v1."""
    out = _prune_config_v1(cfg, k)
    for src, dst in zip(_holders(cfg), _holders(out)):
        n = src.get("num_hidden_layers")       # the source's n (v1 set dst's to k; it changed no nested dict)
        if not isinstance(n, int):
            continue
        for nd, key in _nested_kind_lists(dst, n):
            v = nd[key]
            nd[key] = v[:k] + v[n:]
    return out


def _keep_for_layer_v1(cfg, layer):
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


def keep_for_layer(cfg, layer):
    """v1's K (``_keep_for_layer_v1``), raised so layers 0..K-1 also hold every value of every nested per-layer kind
    list (``_nested_kind_lists``, MM-I11) and of every direct list whose length only ``draft_layer_counts`` explains
    (``per_layer_lens`` minus v1's lengths, counted over its first n entries, DS-I4). Lists with a distinct value per
    layer are ignored, as in v1. Only ever raises v1's K."""
    k = _keep_for_layer_v1(cfg, layer)
    for d in _holders(cfg):
        n = d.get("num_hidden_layers")
        if not isinstance(n, int):
            continue
        v1_lens = _per_layer_len(d, n)
        lists = [nd[key] for nd, key in _nested_kind_lists(d, n)]
        lists += [v for v in d.values() if isinstance(v, list) and len(v) not in v1_lens
                  and len(v) in per_layer_lens(d, n)]
        for v in lists:
            vals = [json.dumps(x, sort_keys=True) for x in v[:n]]
            if len(set(vals)) == n:
                continue
            for val in set(vals):
                k = max(k, vals.index(val) + 1)
    return k


def _cache_key_v1(model, k, keep_mtp):
    h = hashlib.sha256()
    for name in (INDEX, "config.json"):
        with open(os.path.join(model, name), "rb") as fh:
            h.update(fh.read())
    h.update(f"k={k};mtp={int(keep_mtp)};v={_V1_KEY_VERSION}".encode())
    return h.hexdigest()[:12]


def _config_bytes(cfg, k, fn=None):
    """The ``config.json`` text ``build`` writes for ``cfg`` cut to ``k`` (``json.dump(..., indent=2)``)."""
    return json.dumps((fn or prune_config)(cfg, k), indent=2)


def differs_from_v1(cfg, k):
    """Whether this version writes another pruned ``config.json`` than v1 for ``cfg`` cut to ``k`` (False when the
    cut itself is refused: v1 and v2 refuse alike)."""
    try:
        return _config_bytes(cfg, k) != _config_bytes(cfg, k, _prune_config_v1)
    except ValueError:
        return False


def cache_key(model, k, keep_mtp):
    """v1's key when this version writes v1's config for this cut (the shards never differ: ``keep_key`` is v1's), so
    the pruned dir is shared with v1 tasks; else a key of its own (``prune=v2-nested``): never v1's dir name for
    other bytes."""
    with open(os.path.join(model, "config.json")) as fh:
        cfg = json.load(fh)
    if not differs_from_v1(cfg, k):
        return _cache_key_v1(model, k, keep_mtp)
    h = hashlib.sha256()
    for name in (INDEX, "config.json"):
        with open(os.path.join(model, name), "rb") as fh:
            h.update(fh.read())
    h.update(f"k={k};mtp={int(keep_mtp)};v={VERSION};prune=v2-nested".encode())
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


def clear_stale_entry(out, log=sys.stderr):
    """Make the cache path ``out`` buildable (DS-I3 / MM-I8): a symlink whose target holds no ``.prune_done.json``
    (dangling, or a dir another workspace is building or abandoned) is unlinked -- the target is never touched -- and so
    is a stray non-directory file; ``os.rename(tmp, out)`` onto either raised ``NotADirectoryError`` in v1
    (``shutil.rmtree`` silently refuses a symlink). A symlink to a finished prune and a real dir stay. Returns a note
    (what was removed) or None."""
    if os.path.islink(out):
        if os.path.isfile(os.path.join(out, DONE)):
            return None
        target = os.readlink(out)
        why = "missing" if not os.path.exists(out) else f"no {DONE}"
        os.unlink(out)
        note = f"{out} was a symlink to {target} ({why}); removed the link (the target is not touched)"
    elif os.path.lexists(out) and not os.path.isdir(out):
        os.unlink(out)
        note = f"{out} was a stray file; removed it"
    else:
        return None
    log.write(f"[prune] {note}\n")
    return note


def _check_reused(out, cfg, k):
    """A cached dir is reused only when its ``config.json`` is what this code writes for the cut: never silently serve
    a config this version would not write (e.g. a dir a v1 prune of a nested-list config left under a v2 name)."""
    want = _config_bytes(cfg, k)
    try:
        with open(os.path.join(out, "config.json")) as fh:
            got = fh.read()
    except OSError as exc:
        raise PruneError(f"cached prune {out}: config.json unreadable ({exc}); remove the entry and prune again")
    if got != want:
        raise PruneError(f"cached prune {out}: config.json differs from what prune_checkpoint v{VERSION} writes for "
                         f"{k} layers; remove the entry (it was not built by this version) and prune again")


def prune(model, k, cache_dir, *, keep_mtp=False, log=sys.stderr):
    model, cache_dir = os.path.abspath(model), os.path.abspath(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    name = f"{os.path.basename(model.rstrip('/'))}_L{k}_{cache_key(model, k, keep_mtp)}"
    out = os.path.join(cache_dir, name)
    done = os.path.join(out, DONE)
    with open(os.path.join(cache_dir, f".{name}.lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        clear_stale_entry(out, log=log)
        if os.path.isfile(done):
            with open(os.path.join(model, "config.json")) as fh:
                _check_reused(out, json.load(fh), k)
            with open(done) as fh:
                info = json.load(fh)
            info.update(model_dir=out, cached=True)
            return info
        tmp = f"{out}.tmp-{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            stats = build(model, tmp, k, keep_mtp=keep_mtp, log=log)
            info = {"model_dir": out, "source": model, "num_hidden_layers": k, **stats}
            with open(os.path.join(tmp, DONE), "w") as fh:
                json.dump(info, fh)
            shutil.rmtree(out, ignore_errors=True)
            if os.path.lexists(out):
                raise PruneError(f"cannot replace {out} (left after removal: "
                                 f"{'symlink' if os.path.islink(out) else 'entry'}); remove it and prune again")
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
