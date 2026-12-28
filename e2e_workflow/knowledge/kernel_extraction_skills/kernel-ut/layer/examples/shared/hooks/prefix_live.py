# ported from: kernel_workflow/layer/scripts/prefix_live.py @044c6464; changes: siblings from hooks/, synth_ref / mp_harness from <task>/mk_ut/ (rank_exec.py) via _mk_path; tp_group_lock.widen -> rank_exec.lease_group (D-9); reference_io/ summary write dropped (U-L4, PORT). Otherwise byte-identical method code (layer/examples, NOT judge: the judge never imports it).
"""Prefix-live UT-lite (U10): the layer under test rebuilt from the CHECKPOINT inside the harness's own TP rank
processes, its inputs and KV history produced by the model's own prefix layers -- no inference server, no dumped
tensor (docs/ut_lite_design.md §13).

A *vehicle* is the deployed model truncated at the target layer L, built by vLLM's own model class from the pruned
checkpoint the capture server would serve (``prune_checkpoint.prune(model, keep_for_layer(cfg, L))``), with the
framework's weight loader and ``process_weights_after_loading`` (the model-level hook included), under its own
VllmConfig (the capture server's: the task's engine args, ``--enforce-eager -O0``):

* ``target`` vehicle (every harness leg): only layer L is materialised (``get_pp_indices`` -> (L, L+1)); its loaded
  tensors (``layer_capture.layer_tensors``, exactly what ``dump_layer_weights`` writes) are the weight payload the leg
  restores into its own standalone layer L (``restore_layer_weights``, strict) -- so the replay is the dump replay with
  the payload taken from the checkpoint in memory instead of ``layer_weights/rank{r}.pt``.
* ``prefix`` vehicle (the live-reference generator only): every layer 0..K-1 of the pruned model. Seeded token ids
  (``text``, the default: the built-in ``TEXT`` through the model's tokenizer as one continuous token stream, the
  history and the decode tokens consecutive; or ``random_ids`` in the capture's prompt range) are PREFILLED
  through embedding + layers 0..L in chunks of ``max_num_batched_tokens`` with metadata built by every cache's own
  builder (query_len > 1): layer L writes its whole KV history itself (packed fp8_ds_mla records, compressor states,
  indexer K, SWA -- whatever the layer stores). Then ``steps`` decode calls of the truncated model run with the capture
  server's own recorder on layer L (``BoundaryRecorder`` + ``kv_window_extra`` + the index-set tracker): the reference
  has the capture's schema (layer args as the parent model passes them, post-write pages, per-cache records).

The vehicle binds the NATIVE layer class while it is built (a candidate / control overlay rebinds the class in its
module; the parent models look it up there), so prefix layers are always native and the weights always come from the
native class's loading.

Nothing here writes a tensor to disk; the live reference is cached by ``synth_ref`` (activations, unpinned).

CLI (development / acceptance tools; GPU, the task's TP ranks)::

  prefix_live.py checkpoint --task T [--sha]                   prune (MK_PRUNE_CACHE) + the checkpoint facts (json)
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.util
import json
import math
import os
import re
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    # run as a script from a task dir: that dir holds the harness's unittest.py shim, which shadows the stdlib
    # ``unittest`` (torch imports unittest.mock); siblings are loaded by path (_load), never through sys.path
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != HERE]
VERSION = "3"     # 2: index sets canonicalised in every prefix layer (deterministic history); 3: the text source's
                  # cycle_shuffle order (R2: each cycle of TEXT a seeded permutation of its sentences)
PRUNE_CACHE_ENV = "MK_PRUNE_CACHE"
TOKEN_LO, TOKEN_HI = 1000, 30000        # capture_layer.prompts: the capture's prompt id range
TOKEN_KINDS = ("random_ids", "text")
CKPT_FACT = "checkpoint"                # facts/checkpoint.json
_LAYER_KEY = re.compile(r"(?:^|\.)layers\.(\d+)\.")

# A built-in text for the ``text`` token source, the input_source prefix default (USER_DECISIONS D2 / D2b; public-domain
# prose; any natural text works: it only has to give the prefix layers real-language statistics). Tokenised once into ONE
# continuous token stream, cycled token by token when a case needs more tokens than it has (ctx 131072 cycles it many
# times: an accepted trade-off, design doc §13.9); every sequence reads a window of that stream from a seeded offset, its
# KV history and its decode tokens consecutive (a decode token = the stream's next token after the history). The sha256
# of the constant (TEXT_SHA256) is recorded in the manifest's inputs.tokens (so in the reference cache key) and checked.
TEXT = (
    "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness, "
    "it was the epoch of belief, it was the epoch of incredulity, it was the season of Light, it was the season of "
    "Darkness, it was the spring of hope, it was the winter of despair, we had everything before us, we had nothing "
    "before us, we were all going direct to Heaven, we were all going direct the other way. "
    "Call me Ishmael. Some years ago, never mind how long precisely, having little or no money in my purse, and "
    "nothing particular to interest me on shore, I thought I would sail about a little and see the watery part of "
    "the world. It is a way I have of driving off the spleen and regulating the circulation. "
    "In the beginning the Universe was created. This has made a lot of people very angry and been widely regarded "
    "as a bad move. A matrix multiplication of two n by n matrices costs on the order of n cubed operations; the "
    "attention of a transformer layer over a context of length L costs on the order of L squared, which is why long "
    "contexts are served with paged key-value caches, sliding windows, compressed caches and sparse indexers. "
    "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
    "The quick brown fox jumps over the lazy dog. 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144. "
    "Water boils at one hundred degrees Celsius at sea level; at higher altitudes it boils at a lower temperature "
    "because the air pressure is lower. Photosynthesis converts light energy into chemical energy stored in glucose. "
)
TEXT_SHA256 = hashlib.sha256(TEXT.encode("utf-8")).hexdigest()
# The order of TEXT in the stream (R2, design doc §13.9). ``cycle`` (a manifest without ``order``: every task frozen before
# R2): TEXT tokenised once and cycled token by token -- at ctx 131072 the same ~388-token passage repeats ~340 times with
# identical context, and a local attention head can stop looking at its neighbourhood (MiMo layer 5 head 27: the
# negative control that scales the current token's V lost most of its effect, `<dev>/ut_lite_fu` T3). ``cycle_shuffle``
# (the default since R2): TEXT split into sentences (TEXT_SPLIT), cycle c = those sentences in the order of a permutation
# seeded by ``shuffle_seed + c`` joined by single spaces, each cycle tokenised as one string (the model's tokenizer, no
# special tokens), cycles concatenated: still only the built-in text (D2b) and still ONE continuous stream, every
# sequence a window of consecutive tokens from a seeded offset (D2), but no long exact repeats.
TEXT_ORDERS = ("cycle", "cycle_shuffle")
TEXT_ORDER_DEFAULT = "cycle_shuffle"
TEXT_SPLIT = r"(?<=[.])\s+"            # sentence boundary: whitespace after a full stop
TEXT_SHUFFLE_SEED = 1000                # cycle c's permutation: torch.randperm seeded by TEXT_SHUFFLE_SEED + c


def text_sentences():
    """TEXT's sentences (split at TEXT_SPLIT, empty pieces dropped), in TEXT's order."""
    return [x for x in re.split(TEXT_SPLIT, TEXT) if x.strip()]


def text_source(order=TEXT_ORDER_DEFAULT):
    """``inputs.tokens`` of the ``text`` source (manifest / dev manifest): the built-in text's sha256 and, for
    ``cycle_shuffle`` (the default), the order scheme (it is in the manifest, so in the reference cache key). ``cycle``
    gives the pre-R2 record (no ``order``), which a manifest frozen before R2 holds."""
    if order not in TEXT_ORDERS:
        raise PrefixError(f"unknown text order {order!r} (have {TEXT_ORDERS})")
    src = {"kind": "text", "sha256": TEXT_SHA256, "chars": len(TEXT)}
    if order != "cycle":
        src.update(order=order, split=TEXT_SPLIT, sentences=len(text_sentences()), shuffle_seed=TEXT_SHUFFLE_SEED)
    return src


class PrefixError(RuntimeError):
    """A prefix-live task that cannot be built or generated (a clear refusal, never a silent fallback)."""


# ---------------------------------------------------------------------------------------------------------
# small helpers (no torch)
# ---------------------------------------------------------------------------------------------------------

_MODS = {}


# PORT(plumbing, INTERFACE.md section 2): an OLD task vendored every file flat in <task>/; the method files now sit in
# <task>/hooks/ (this file's dir) and the judge runtime in <task>/mk_ut/ (layer_compare -> compare.py, mp_harness ->
# rank_exec.py, synth_ref same name). _mk_path(d, name) is where OLD's <d>/<name>.py lives now.
_MK_HOOKS = os.path.dirname(os.path.abspath(__file__))
_MK_JUDGE = {"synth_ref": "synth_ref", "harness_lib": "harness_lib", "layer_compare": "compare", "mp_harness": "rank_exec"}


def _mk_path(d, name):
    """OLD ``<d>/<name>.py``: a judge module -> ``<task>/mk_ut/<file>`` (``d`` when it holds mk_ut/, else the parent of
    this hooks/ dir); any other module -> this hooks/ dir."""
    if name in _MK_JUDGE:
        task = d if d and os.path.isdir(os.path.join(d, "mk_ut")) else os.path.dirname(_MK_HOOKS)
        return os.path.join(task, "mk_ut", f"{_MK_JUDGE[name]}.py")
    return os.path.join(_MK_HOOKS, f"{name}.py")


def _load(name):
    """A sibling module of this file (vendored next to it in a task) by path, loaded once."""
    if name not in _MODS:
        spec = importlib.util.spec_from_file_location(f"_pl_{name}", _mk_path(HERE, name))  # PORT
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _MODS[name] = m
    return _MODS[name]


def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def is_prefix(meta=None, man=None):
    """True for a UT-lite task whose inputs come from the in-process prefix model (``input_source: prefix``)."""
    src = (man or {}).get("input_source") or (meta or {}).get("input_source")
    return str((meta or {}).get("ut_mode") or "dump") == "lite" and src == "prefix"


def target_of(meta):
    """``module:Class`` of the layer under test."""
    t = (meta.get("candidate_bind") or {}).get("target")
    if not t:
        t = str(meta.get("target_callable") or "")
        t = t[:-len(".forward")] if t.endswith(".forward") else t
    if ":" not in t:
        raise PrefixError(f"meta has no layer target (candidate_bind.target / target_callable): {t!r}")
    return t


def layer_of(meta):
    if meta.get("representative_index") is None:
        raise PrefixError("meta.representative_index is missing")
    return int(meta["representative_index"])


def decoder_layer(name):
    """Decoder-layer index of a checkpoint key (``prune_checkpoint.decoder_layer``)."""
    return _load("prune_checkpoint").decoder_layer(name)


def prune_cache_dir():
    return os.environ.get(PRUNE_CACHE_ENV) or os.path.expanduser("~/.cache/mk_pruned")


def pruned_model(meta, *, build=True):
    """(pruned dir, K): the checkpoint cut to ``keep_for_layer(cfg, L)`` layers, as capture_layer serves it (same
    function, same cache key; ``MK_PRUNE_CACHE``). ``build`` False: only resolve an existing one."""
    pc = _load("prune_checkpoint")
    model = os.path.abspath(meta["model_path"])
    cfg = _json(os.path.join(model, "config.json"))
    if cfg is None:
        raise PrefixError(f"{model}: no config.json (meta.model_path)")
    k = pc.keep_for_layer(cfg, layer_of(meta))
    if build:
        info = pc.prune(model, k, prune_cache_dir(), log=sys.stderr)
        return info["model_dir"], k
    name = f"{os.path.basename(model.rstrip('/'))}_L{k}_{pc.cache_key(model, k, False)}"
    out = os.path.join(prune_cache_dir(), name)
    if not os.path.isfile(os.path.join(out, ".prune_done.json")):
        raise PrefixError(f"no pruned checkpoint {out} (run `prefix_live.py checkpoint --task <task>` or "
                          f"prune_checkpoint.py --model {model} --keep-layers {k}, MK_PRUNE_CACHE={prune_cache_dir()})")
    return out, k


def checkpoint_facts(meta, model_dir, k, *, sha=True):
    """facts/checkpoint.json: what the weights are a function of -- the source checkpoint, the cut, every shard of the
    pruned checkpoint (size and, with ``sha``, sha256), the index and config."""
    pc = _load("prune_checkpoint")
    idx = os.path.join(model_dir, pc.INDEX)
    index = _json(idx, {}) or {}
    shards = {}
    for f in sorted(set((index.get("weight_map") or {}).values())):
        p = os.path.join(model_dir, f)
        shards[f] = {"bytes": os.path.getsize(p), **({"sha256": _sha_file(p)} if sha else {})}
    return {"schema": "mk.prefix_checkpoint/1", "source": os.path.abspath(meta["model_path"]),
            "layer": layer_of(meta), "keep_layers": int(k), "prune_version": pc.VERSION,
            "pruned_name": os.path.basename(model_dir.rstrip("/")),
            "index_sha256": _sha_file(idx), "config_sha256": _sha_file(os.path.join(model_dir, "config.json")),
            "shards": shards}


def check_checkpoint(task, meta, model_dir, *, full=False):
    """Problems of the pruned checkpoint against the task's pin (facts/checkpoint.json): name, index / config sha,
    every shard's size (``full``: and sha256). [] when it matches (or the task has no pin yet)."""
    pin = _json(os.path.join(task, "facts", f"{CKPT_FACT}.json"))
    if pin is None:
        return []
    out = []
    if pin.get("pruned_name") != os.path.basename(model_dir.rstrip("/")):
        out.append(f"pruned checkpoint {os.path.basename(model_dir)} != pinned {pin.get('pruned_name')}")
    pc = _load("prune_checkpoint")
    for what, f in (("index_sha256", pc.INDEX), ("config_sha256", "config.json")):
        if _sha_file(os.path.join(model_dir, f)) != pin.get(what):
            out.append(f"{f} differs from the pin")
    for f, rec in (pin.get("shards") or {}).items():
        p = os.path.join(model_dir, f)
        if not os.path.isfile(p):
            out.append(f"shard {f} missing")
        elif os.path.getsize(p) != rec.get("bytes"):
            out.append(f"shard {f}: {os.path.getsize(p)} bytes != pinned {rec.get('bytes')}")
        elif full and rec.get("sha256") and _sha_file(p) != rec["sha256"]:
            out.append(f"shard {f}: sha256 differs from the pin")
    return out


# ---------------------------------------------------------------------------------------------------------
# the vehicle (GPU, inside a TP rank process whose distributed runtime is initialised)
# ---------------------------------------------------------------------------------------------------------

def native_class(target):
    """(module, attribute name, native class) of ``module:Class``: the class currently bound there, or -- under a
    candidate / control overlay that rebound it -- the native class in its MRO (adapters subclass the native layer)."""
    mod_name, _, cls_name = target.partition(":")
    mod = importlib.import_module(mod_name)
    cur = getattr(mod, cls_name)
    for c in getattr(cur, "__mro__", ()):
        if c.__module__ == mod_name and c.__qualname__ == cls_name:
            return mod, cls_name, c
    raise PrefixError(f"{target}: the bound class {cur!r} is not (a subclass of) the native {cls_name}; the prefix "
                      "vehicle needs the native layer class")


@contextlib.contextmanager
def _bound(mod, name, cls):
    old = getattr(mod, name)
    setattr(mod, name, cls)
    try:
        yield
    finally:
        setattr(mod, name, old)


# vLLM internals read below ({module: [dotted names]}; a tuple = alternatives, newest API first, at least one
# must resolve). framework_reads.py collects every VLLM_READS* dict; tests/test_vllm_reads.py resolves them in the
# installed vLLM.
VLLM_READS_VEHICLE = {
    "vllm.distributed.utils": ["get_pp_indices"],
    "vllm.engine.arg_utils": ["EngineArgs", "EngineArgs.create_engine_config"],
    "vllm.config": ["set_current_vllm_config"],
    "vllm.model_executor.model_loader.utils": ["initialize_model", "process_weights_after_loading"],
    "vllm.utils.torch_utils": ["set_default_torch_dtype"],
}


@contextlib.contextmanager
def _pp_range(start, end):
    """``make_layers`` builds only layers [start, end) (the others are ``PPMissingLayer``, skipped by the loaders)."""
    import vllm.distributed.utils as du
    orig = du.get_pp_indices

    def patched(num_hidden_layers, pp_rank, pp_size):
        return min(int(start), num_hidden_layers), min(int(end), num_hidden_layers)
    du.get_pp_indices = patched
    try:
        yield
    finally:
        du.get_pp_indices = orig


def vehicle_config(meta, model_dir):
    """The capture server's VllmConfig for the pruned checkpoint: the task's engine args, eager, -O0."""
    from vllm.engine.arg_utils import EngineArgs
    engine = dict((meta.get("regime") or {}).get("engine") or {})
    engine.update(enforce_eager=True, optimization_level=0)
    return EngineArgs(model=model_dir, **engine).create_engine_config()


def checkpoint_weights(model_dir, keep):
    """(name, CPU tensor) of every checkpoint tensor ``keep(name)`` selects, shard by shard (safetensors)."""
    from safetensors import safe_open
    pc = _load("prune_checkpoint")
    index = _json(os.path.join(model_dir, pc.INDEX))
    if index is None:
        raise PrefixError(f"{model_dir}: no {pc.INDEX}")
    by_file = {}
    for name, f in index["weight_map"].items():
        if keep(name):
            by_file.setdefault(f, []).append(name)
    for f in sorted(by_file):
        with safe_open(os.path.join(model_dir, f), framework="pt", device="cpu") as s:
            for name in sorted(by_file[f]):
                yield name, s.get_tensor(name)


def find_layer(model, cls, index):
    """(module path, module) of decoder layer ``index`` (an instance of ``cls``) in ``model``."""
    lc = _load("layer_capture")
    hits = [(p, m) for p, m in model.named_modules()
            if isinstance(m, cls) and (p.endswith(f"layers.{index}") or lc.layer_index(m, p) == index)]
    if len(hits) != 1:
        raise PrefixError(f"{len(hits)} instances of {cls.__name__} with layer index {index} in the vehicle "
                          f"({[p for p, _ in hits][:4]})")
    return hits[0]


def constructor_prefix(layer, vcfg, index):
    """The ``prefix`` the parent model constructed layer ``index`` with (what its registry names -- attention
    ``layer_name`` / cache module prefixes -- and a quantization config's ignore lists are keyed on), read off the
    registry names of the layer's KV-cache modules (``freeze_layer.layer_prefix``'s rule on a capture's cache keys).
    It is not always the module path: MiMo's Omni wrapper holds the text model under ``language_model`` while its layers
    are built as ``model.layers.<i>``. None without a registered cache module."""
    lc = _load("layer_capture")
    reg = getattr(vcfg.compilation_config, "static_forward_context", None) or {}
    pat = re.compile(rf"^(.*?\blayers\.{int(index)})(?:\.|$)")
    found = {m.group(1) for k, _p, _m in lc.kv_cache_layers(layer, reg, keep_empty=True)
             for m in [pat.match(str(k))] if m}
    return found.pop() if len(found) == 1 else None


class Vehicle:
    """The truncated model of one TP rank: ``model``, its ``vcfg``, layer L (``layer`` at ``path``), its
    constructor record (``ctor``: ``layer_capture.record_ctor_extras``), timings."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def free(self):
        import gc
        import torch
        for k in ("model", "layer", "ctor", "engine"):
            self.__dict__.pop(k, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def build_vehicle(meta, *, mode, device, model_dir=None, k=None, weights=True):    # PORT (MKFIX7): weights
    """The truncated model on this rank: ``mode`` "target" (layer L only) or "prefix" (layers 0..K-1, all real).
    The caller has initialised the distributed runtime (``LayerEnv.build`` / ``runtime_init``). ``weights=False``
    (PORT (MKFIX7) ``context_groups``: the structure only, e.g. on the ``meta`` device): no checkpoint read, no
    ``process_weights_after_loading``."""
    import torch
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.utils import initialize_model, process_weights_after_loading
    from vllm.utils.torch_utils import set_default_torch_dtype
    lc = _load("layer_capture")
    if mode not in ("target", "prefix"):
        raise ValueError(mode)
    L = layer_of(meta)
    if model_dir is None:
        model_dir, k = pruned_model(meta, build=False)
    t0 = time.time()
    vcfg = vehicle_config(meta, model_dir)
    mod, cname, native = native_class(target_of(meta))
    lc.wrap_init(native)
    if mode == "target":
        start, end = L, L + 1
        keep = lambda n: decoder_layer(n) == L  # noqa: E731
    else:
        start, end = 0, int(k)
        keep = lambda n: decoder_layer(n) is None or decoder_layer(n) < int(k)  # noqa: E731
    dev = torch.device(device)
    with set_current_vllm_config(vcfg):
        mc = vcfg.model_config
        with _bound(mod, cname, native), _pp_range(start, end), set_default_torch_dtype(mc.dtype):
            with torch.device(dev):
                model = initialize_model(vllm_config=vcfg)
            t1 = time.time()
            if weights:     # PORT (MKFIX7) (context_groups: structure only)
                model.load_weights(checkpoint_weights(model_dir, keep))
            t2 = time.time()
            if weights:     # PORT (MKFIX7)
                process_weights_after_loading(model, mc, dev)
        model.eval()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    path, layer = find_layer(model, native, L)
    ctor = lc._CTOR.get(id(layer)) or {}
    prefix = constructor_prefix(layer, vcfg, L) or path
    return Vehicle(model=model, vcfg=vcfg, layer=layer, path=path, prefix=prefix, ctor=ctor, native=native, mode=mode, L=L,
                   k=int(k) if k is not None else None, model_dir=model_dir, device=dev,
                   seconds={"init": round(t1 - t0, 2), "load": round(t2 - t1, 2), "postprocess": round(time.time() - t2, 2)})


def payload(veh):
    """``dump_layer_weights``' payload of the vehicle's layer L, in memory (tensors stay on the device), plus its
    json index (``layer_weights/rank{r}.json`` format)."""
    lc = _load("layer_capture")
    skipped, aliases = [], {}
    tattrs = {a: {} for a in lc.TENSOR_ATTRS}
    t = lc.layer_tensors(veh.layer, skip_ids=(veh.ctor or {}).get("tensor_ids"), skipped=skipped, aliases=aliases,
                         tensor_attrs=tattrs)
    p = {k: dict(v) for k, v in t.items()}
    cls = f"{type(veh.layer).__module__}:{type(veh.layer).__qualname__}"
    p["layer_class"] = cls
    if skipped:
        p["ctor_skipped"] = skipped
    index = {k: {n: [list(v.shape), str(v.dtype).replace("torch.", ""), list(v.stride())] for n, v in t[k].items()}
             for k in lc.KINDS}
    index["layer_class"] = cls
    if skipped:
        index["ctor_skipped"] = skipped
    if aliases:
        index["aliases"] = aliases
    tattrs = {a: v for a, v in tattrs.items() if v}
    if tattrs:
        index["tensor_attrs"] = tattrs
    index["nbytes"] = sum(v.numel() * v.element_size() for k in lc.KINDS for v in t[k].values())
    return p, index


def ctor_record(veh):
    """``layer_weights/ctor.json`` content of the vehicle's layer L (None without constructor extras)."""
    rec = veh.ctor or {}
    if not rec.get("extras"):
        return None
    return {"layer_class": f"{veh.native.__module__}:{veh.native.__qualname__}", "extras": rec["extras"]}


def _pinned_model(meta, task):
    """The pruned checkpoint of a task, checked against its pin (facts/checkpoint.json: name, index / config sha,
    shard sizes; the full shard sha256 is verify_freeze's static check)."""
    model_dir, k = pruned_model(meta, build=False)
    if task:
        bad = check_checkpoint(task, meta, model_dir)
        if bad:
            raise PrefixError(f"{task}: the pruned checkpoint does not match facts/{CKPT_FACT}.json: " + "; ".join(bad[:4]))
    return model_dir, k


def weights_for(meta, device, task=None):
    """(payload, ctor json | None, index, info) of layer L from the checkpoint: a target vehicle built, read, freed."""
    model_dir, k = _pinned_model(meta, task)
    veh = build_vehicle(meta, mode="target", device=device, model_dir=model_dir, k=k)
    try:
        p, index = payload(veh)
        info = {"seconds": dict(veh.seconds), "model_dir": veh.model_dir, "keep_layers": veh.k, "path": veh.path,
                "prefix": veh.prefix, "index": veh.L}
        return p, ctor_record(veh), index, info
    finally:
        veh.free()


FACTS_ENV = "MK_PREFIX_FACTS"     # "1" (Freeze's capture slot only): the generator ranks also write the in-process facts


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
    os.replace(tmp, path)


def served_cache(vcfg):
    """A hybrid (attention + Mamba-style) model's cache sizes as the served worker aligns them
    (``Platform.update_block_size_for_backend`` -> ``_align_hybrid_block_size``: the attention block raised so its page
    holds a Mamba page, the Mamba page padded to it, ``mamba_block_size`` = the block size with prefix caching). That
    alignment needs the model's attention layers registered: the prefix vehicle has them, a lone layer-L runtime whose
    only cache is a state cache does not, so ``cases_vllm.LayerEnv`` applies these recorded values. {} for a model
    that is not hybrid."""
    mc, cc = getattr(vcfg, "model_config", None), getattr(vcfg, "cache_config", None)
    if mc is None or cc is None or not getattr(mc, "is_hybrid", False):
        return {}
    return {k: getattr(cc, k, None) for k in ("block_size", "mamba_block_size", "mamba_page_size_padded")}


def generate_for(task, meta, rank, device):
    """The generator path of ``LayerEnv.build`` (``synth_ref build`` pool, native overlay): a prefix vehicle, the
    live reference of the task's manifest (saved to the synth_ref cache), and layer L's payload for the pool's own
    layer. With ``MK_PREFIX_FACTS=1`` (Freeze) also the facts only this process can see: ``layer_weights/rank{r}.json``
    (the loaded tensors' index, no tensor), ``layer_weights/ctor.json`` (rank 0) and ``facts/prefix_rank{r}.json``
    (timings, memory). PORT (MKUT8): OLD also wrote ``reference_io/rank{r}.json`` (U-L4: no longer)."""
    import torch
    sr, lc = _load("synth_ref"), _load("layer_capture")
    task = os.path.abspath(task)
    man = sr.manifest(task)
    model_dir, k = _pinned_model(meta, task)
    t0 = time.time()
    veh = build_vehicle(meta, mode="prefix", device=device, model_dir=model_dir, k=k)
    t1 = time.time()
    # PORT (MKCA4-T16): with the sorted-top-k regime the target layer's calls are watched for reads of the patched
    # flag (ref["mk_moe_topk"] -> the capture's facts/moe_topk.json: the proof prepare_direct / the hand-back gate
    # need to leave mk_guard.json without moe_topk_order)
    watch = moe_topk_watch(veh.layer) if sorted_topk_env() else None
    try:
        ref = generate(veh, meta, man)
        if watch is not None:   # PORT (MKCA4-T16)
            ref["mk_moe_topk"] = watch.close()
        sc = served_cache(veh.vcfg)
        if sc:
            ref["served_cache"] = sc
        t2 = time.time()
        p, index = payload(veh)
        ctor = ctor_record(veh)
    finally:
        if watch is not None:   # PORT (MKCA4-T16): hooks off on any exit (close is idempotent)
            watch.close()
        veh.free()
    timing = ref.pop("_prefix", {})
    info = {"rank": int(rank), "vehicle": dict(veh.seconds), "vehicle_s": round(t1 - t0, 2),
            "generate_s": round(t2 - t1, 2), "cases": timing.get("timing"), "model_dir": model_dir, "keep_layers": k,
            "prefill_chunk": timing.get("chunk"), "canonicalised_layers": timing.get("canonicalised_layers"),
            "path": veh.path, "prefix": veh.prefix, "index": veh.L,
            "n_steps": len(ref["steps"]), "max_mem_gib": round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2)}
    path = sr.save(task, rank, ref, meta)
    print(f"[prefix_live] rank {rank}: live reference {len(ref['steps'])} steps -> {path} (vehicle {t1 - t0:.1f}s, "
          f"generate {t2 - t1:.1f}s)", flush=True)
    if os.environ.get(FACTS_ENV) == "1":
        _write_json(os.path.join(task, "layer_weights", f"rank{int(rank)}.json"), index)
        if ctor and int(rank) == 0:
            _write_json(os.path.join(task, "layer_weights", "ctor.json"), dict(ctor, skipped_tensors=p.get("ctor_skipped") or []))
        # PORT (MKUT8): no reference_io/rank<r>.json summary here (U-L4: a hook never writes reference_io/; the
        # judge needs none); MK_PREFIX_FACTS=1 (set by facts_writer.capture_writes_facts in the capture
        # only) writes layer_weights/ + facts/prefix_rank*.json, which plan_controls / router_spec read.
        _write_json(os.path.join(task, "facts", f"prefix_rank{int(rank)}.json"), info)
    return ref, p, ctor, info


# PORT (MKCA4-T16): the target layer's reads of the sorted-top-k patch's flag (facts/moe_topk.json)
SORTED_TOPK_ENV = "MK_SORTED_MOE_TOPK"          # == cases_vllm.SORTED_MOE_TOPK_ENV
FUSED_MOE_PKG = "vllm.model_executor.layers.fused_moe"     # FusedMoE, its routers and experts are defined here


def sorted_topk_env():
    """PORT (MKCA4-T16): the regime's MK_SORTED_MOE_TOPK value when it asks for the sorted top-k
    (cases_vllm.sorted_moe_topk), else None."""
    v = str(os.environ.get(SORTED_TOPK_ENV) or "")
    return v if v not in ("", "0") else None


class moe_topk_watch:     # noqa: N801  (used as a function: moe_topk_watch(layer).close())
    """PORT (MKCA4-T16): counts ``layer``'s forward calls and the reads of the sorted-top-k patch's flag inside them
    (``cases_vllm.sorted_moe_topk_state``; reads in any other layer -- a prefix layer's router -- are outside the
    windows). ``close()`` (idempotent) removes the hooks and returns the stamp: ``patched`` (the counting patch is
    installed), ``target_calls`` (complete calls), ``flag_reads`` (inside them), ``flag_reads_process``,
    ``incomplete`` (a call that never returned), ``moe_modules`` (the layer's modules whose class or a base class
    comes from vLLM's fused_moe package)."""

    def __init__(self, layer, cv=None):
        self.cv = cv if cv is not None else _load("cases_vllm")
        self.layer, self.calls, self.reads, self.depth, self.start = layer, 0, 0, 0, 0
        self.moe = sorted(n for n, m in layer.named_modules() if n and any(
            str(getattr(c, "__module__", "") or "").startswith(FUSED_MOE_PKG) for c in type(m).__mro__))
        self.handles = [layer.register_forward_pre_hook(self._pre), layer.register_forward_hook(self._post)]
        self.stamp = None

    def _pre(self, *_a, **_k):
        if self.depth == 0:
            self.start = self.cv.sorted_moe_topk_state()["reads"]
        self.depth += 1

    def _post(self, *_a, **_k):
        self.depth -= 1
        if self.depth == 0:
            self.reads += self.cv.sorted_moe_topk_state()["reads"] - self.start
            self.calls += 1

    def close(self):
        if self.stamp is None:
            for h in self.handles:
                h.remove()
            st = self.cv.sorted_moe_topk_state()
            self.stamp = {"env": f"{SORTED_TOPK_ENV}={os.environ.get(SORTED_TOPK_ENV, '')}",
                          "patched": st["patched"], "counting": st["counting"], "target_calls": self.calls,
                          "flag_reads": self.reads, "flag_reads_process": st["reads"],
                          "incomplete": self.depth != 0, "moe_modules": self.moe,
                          "layer": f"{type(self.layer).__module__}.{type(self.layer).__qualname__}"}
        return self.stamp


# ---------------------------------------------------------------------------------------------------------
# the prefix engine: KV caches of layers 0..L, prefill / decode metadata, forward
# ---------------------------------------------------------------------------------------------------------

class _Stop(Exception):
    pass


def _layer_no(name):
    m = _LAYER_KEY.search(name + ".")
    return int(m.group(1)) if m else None


def served_specs(vcfg, specs, configs=None, groups=None):
    """{layer name: KV-cache spec} as the SERVER allocates them: the engine core groups the layers of the whole model
    and unifies a hybrid model's specs (``get_global_kv_cache_groups``: e.g. MiMo's full-attention layers get 32-token
    blocks next to its sliding-window layers, 16 alone), so a layer's served block size is not its own
    ``get_kv_cache_spec`` alone. Unchanged when this vLLM has no such API. ``configs``: the layer configs of a vLLM that
    has them (``layer_capture.vllm_kv_layer_configs``); ``groups`` (a dict) receives {layer name: its engine-core
    group}."""
    lc = _load("layer_capture")
    served = lc.vllm_served_kv(vcfg, specs, configs)
    if served is None:
        return dict(specs)
    out = {n: sg[0] for n, sg in served.items()}
    if groups is not None:
        groups.update({n: sg[1] for n, sg in served.items()})
    missing = sorted(set(specs) - set(out))
    if missing:
        raise PrefixError(f"the engine core's KV-cache groups miss layers {missing[:4]}")
    return out


# PORT (MKFIX7): the deployment's context-carrying attention metadata for a layer whose own metadata has no context.
CONTEXT_PROBE_BLOCKS = 2        # the probe decode batch of a candidate group: one sequence of 2 blocks + 1 token


def context_groups(meta, device, task=None):
    """``(groups, seen, keep)``: the KV-cache groups of the DEPLOYED model whose attention metadata carries the step's
    context, for a layer whose own metadata does not (PORT (MKFIX7): a linear-attention / GDN layer's entry has no sequence
    length at all; a DeepSeek-V4 SWA entry holds it only on the device). The deployment's runner builds one metadata
    per KV-cache group of the WHOLE model from one ``CommonAttentionMetadata`` per step and publishes them all in
    ``ForwardContext.attn_metadata``; the attention groups copy ``max_seq_len`` (the step's largest post-step seq_len,
    the MKCTX1 context) into their metadata, and the reference step-view reader (``framework_views/vllm_*/step_view.py``
    ``context_of``) reads the first entry that has one. The single-layer harness publishes only its own layer's entry,
    so the reader saw no context and every call was refused (T03, T16 under 942a10c5).

    Built here from the task's own pruned checkpoint config (the capture server's VllmConfig, the K kept layers: the
    deployed model's first layers, e.g. Qwen3.5 layer 3 = full attention, DeepSeek-V4 layers 2, 3 = compressed sparse
    MLA + indexer), on the ``meta`` device (no weight, no checkpoint read): every cache of a layer other than L gets
    its one-layer ``AttentionGroup`` + metadata builders as the worker creates them (``Engine.__init__``), and is
    KEPT only when the metadata its builder builds for a probe decode batch carries an int ``max_seq_len`` EQUAL to
    the probe's true post-step seq_len (never a window, a capacity or a state size). ``seen``: every candidate with
    what its metadata carried (the record). ``keep``: objects the builders may still reference (the vehicle's
    config / model). ``groups`` empty = the deployed model has no such entry in its first K layers: the harness then
    publishes none and the claims refuse (fail closed)."""
    import torch
    from vllm.config import set_current_vllm_config
    from vllm.platforms import current_platform
    from vllm.v1.worker.utils import AttentionGroup
    try:
        from vllm.v1.kv_cache_interface import AttentionSpec
    except ImportError:
        AttentionSpec = ()
    lc, fw = _load("layer_capture"), _load("fw_vllm")
    model_dir, k = _pinned_model(meta, task)
    veh = build_vehicle(meta, mode="prefix", device="meta", model_dir=model_dir, k=k, weights=False)
    dev = torch.device(device)
    groups, seen = [], []
    with set_current_vllm_config(veh.vcfg):
        if hasattr(current_platform, "update_block_size_for_backend"):
            current_platform.update_block_size_for_backend(veh.vcfg)
        raw, configs = lc.vllm_kv_layer_configs(veh.vcfg)
        reg = veh.vcfg.compilation_config.static_forward_context
        found = lc.kv_cache_layers(veh.model, reg, names=set(raw))
        # as the engine core (Engine.__init__): the layout from every layer's backend of the slice, on the vehicle's
        # own cache_config (the builders read it), then the model-wide grouping
        lc.vllm_resolve_kv_layout(veh.vcfg, [m.get_attn_backend() for _, _, m in found], [raw[n] for n, _, _ in found],
                                  None if configs is None else [configs[n] for n, _, _ in found])
        kv_groups = {}
        specs = served_specs(veh.vcfg, raw, configs, groups=kv_groups)
        workspace = None
        for gid, (name, path, m) in enumerate(found):
            li = _layer_no(name)
            if li is None or li == veh.L:
                continue
            spec = specs[name]
            group = AttentionGroup(m.get_attn_backend(), [name], spec, gid)
            lc.create_group_builders(group, veh.vcfg, dev,
                                     kernel_block_size=spec.block_size if isinstance(spec, AttentionSpec) else None,
                                     kv_cache_group=kv_groups.get(name))
            workspace = fw.share_builder_workspace(group, workspace)
            c = argparse.Namespace(name=name, layer=li, group=group, bs=int(spec.block_size))
            # review m9: probed at a short length AND at the harness maximum (max_model_len - 1 = N): a builder that
            # reports min(seq_len, window) or a capacity is not selected (instead of failing every later step)
            probes = [CONTEXT_PROBE_BLOCKS * c.bs + 1]
            mml = getattr(getattr(veh.vcfg, "model_config", None), "max_model_len", None)
            if isinstance(mml, int) and mml - 1 > probes[0]:
                probes.append(mml - 1)
            got, cls = [], None
            for probe in probes:
                md = fw.context_metadata([c], [probe], 1, dev, check=False)[name]
                ms = getattr(md, "max_seq_len", None)
                got.append(ms if isinstance(ms, int) and not isinstance(ms, bool) else None)
                cls = type(md).__name__
            rec = {"name": name, "layer": li, "metadata_cls": cls, "block_size": c.bs, "probe_seq_lens": probes,
                   "max_seq_lens": got, "max_seq_len": got[0]}
            rec["context"] = got == probes
            seen.append(rec)
            if rec["context"]:
                groups.append(c)
    return groups, seen, veh


# Engine: the prefix vehicle's caches (KV-cache API through layer_capture's shims: layer_capture.VLLM_READS_KV).
VLLM_READS_ENGINE = {
    "vllm.config": ["set_current_vllm_config"],
    "vllm.platforms": ["current_platform"],
    "vllm.forward_context": ["set_forward_context(slot_mapping)"],
    "vllm.v1.worker.utils": ["AttentionGroup"],
    "vllm.v1.kv_cache_interface": ["AttentionSpec", "AttentionSpec.page_size_bytes", "KVCacheTensor",
                                   "compute_layout_strides", "create_kv_cache_views",
                                   ("AttentionSpec.get_block_stride_alignment", None)],
    "vllm.v1.attention.backend": ["CommonAttentionMetadata", "CommonAttentionMetadata._token_to_req_indices_cache"],
    "vllm.distributed": ["init_distributed_environment", "initialize_model_parallel", "model_parallel_is_initialized",
                         "set_custom_all_reduce"],
    # optional probe: the served block size (Engine.__init__, as cases_vllm.LayerEnv)
    "vllm.platforms.interface": [("Platform.update_block_size_for_backend", None)],
}


class Engine:
    """Every KV cache of layers 0..L of a prefix vehicle, each with its own one-layer ``AttentionGroup`` + metadata
    builder (as ``cases_vllm.LayerEnv.init_caches`` / the worker), laid out per sequence from position 0; one call
    = one batch of sequences each extending by ``q`` tokens (prefill chunk q >= 2, or a decode step q = 1)."""

    def __init__(self, veh):
        import torch
        from vllm.config import set_current_vllm_config
        from vllm.platforms import current_platform
        from vllm.v1.worker.utils import AttentionGroup
        try:
            from vllm.v1.kv_cache_interface import AttentionSpec
        except ImportError:
            AttentionSpec = ()
        self.veh, self.cv, self.lc = veh, _load("cases_vllm"), _load("layer_capture")
        self.device = veh.device
        L = veh.L
        with set_current_vllm_config(veh.vcfg):
            if hasattr(current_platform, "update_block_size_for_backend"):
                current_platform.update_block_size_for_backend(veh.vcfg)
            raw, configs = self.lc.vllm_kv_layer_configs(veh.vcfg)
            reg = veh.vcfg.compilation_config.static_forward_context
            found = self.lc.kv_cache_layers(veh.model, reg, names=set(raw))
            # as the engine core: the layout from every layer's backend first, then the model-wide grouping
            self.layout = self._kv_layout([m for _, _, m in found], [raw[n] for n, _, _ in found],
                                          None if configs is None else [configs[n] for n, _, _ in found])
            kv_groups = {}
            specs = served_specs(veh.vcfg, raw, configs, groups=kv_groups)
            found = [f for f in found if _layer_no(f[0]) is not None and _layer_no(f[0]) <= L]
            if not any(_layer_no(f[0]) == L for f in found):
                raise PrefixError(f"layer {L} has no KV cache in the vehicle (registry {sorted(specs)[:6]})")
            self.caches, workspace = [], None
            for gid, (name, path, m) in enumerate(found):
                spec = specs[name]
                group = AttentionGroup(m.get_attn_backend(), [name], spec, gid)
                self.lc.create_group_builders(group, veh.vcfg, self.device,
                                              kernel_block_size=spec.block_size if isinstance(spec, AttentionSpec)
                                              else None, kv_cache_group=kv_groups.get(name))
                if getattr(group, "kernel_block_size", None) is not None and not (
                        hasattr(group, "map_kv_cache_to_kernel_blocks") and hasattr(group, "map_to_kernel_block_table")):
                    raise PrefixError(f"cache {name}: the backend splits its {spec.block_size}-token blocks into "
                                      f"{group.kernel_block_size}-token kernel blocks (not supported)")
                # GLM-5.3: a hybrid model's manager blocks (e.g. 1152 tokens, sized to the Mamba page)
                # are split into the backend's kernel blocks by the AttentionGroup itself, as in the worker
                # (build_metadata maps the manager block table, map_kv_cache_to_kernel_blocks the bound view); the
                # engine keeps manager-unit block tables and slots (a token's slot is the same in both units).
                for b in group.metadata_builders:
                    if workspace is None:
                        if hasattr(b, "_get_workspace_buffer"):
                            workspace = b._get_workspace_buffer()
                    elif hasattr(b, "set_workspace_buffer"):
                        b.set_workspace_buffer(workspace)
                try:
                    slots = self.lc.kv_served_uses_slot_mapping(spec, None if configs is None else configs.get(name),
                                                                kv_groups.get(name))
                except ValueError as e:
                    raise PrefixError(f"cache {name}: {e}") from None
                self.caches.append(argparse.Namespace(name=name, path=path, module=m, spec=spec, group=group,
                                                      bs=int(spec.block_size), slots=slots))
        self.mnbt = int(getattr(veh.vcfg.scheduler_config, "max_num_batched_tokens", 0) or 8192)
        # Unordered index sets (layer_capture: a parallel top-k writes the SET of selected indices in a run-dependent
        # order, and the sparse attention accumulates in that order): the harness canonicalises them after their writer
        # on every leg, the capture's recorder in the recorded steps. The prefix model does the same in every layer
        # 0..L (the parent-supplied integer [rows, k] buffers, e.g. DeepSeek-V4 / GLM topk_indices_buffer; writers =
        # the innermost modules holding them), so the history prefill and the prefix layers' decode are a function of
        # the tokens only. Layer L's own hooks are off while the recorder (which canonicalises itself) is installed.
        self._iset, self._iset_specs = {}, {}
        for i in range(L + 1):
            lay = next((m for p, m in veh.model.named_modules() if p.endswith(f"layers.{i}")
                        and type(m).__name__ != "PPMissingLayer"), None)
            rec = self.lc._CTOR.get(id(lay)) or {} if lay is not None else {}
            bufs = {k: v for k, v in (rec.get("tensors") or {}).items() if self.lc.is_index_buffer(v)}
            if bufs:
                self._iset_specs[i] = (lay, bufs)
                self._canon(i, True)
        nxt = next((m for p, m in veh.model.named_modules() if p.endswith(f"layers.{L + 1}")
                    and not type(m).__name__ == "PPMissingLayer"), None)
        self._stop = nxt.register_forward_pre_hook(self._raise) if nxt is not None else None
        del torch

    @staticmethod
    def _raise(*_a, **_k):
        raise _Stop()

    def _canon(self, i, on):
        """Layer ``i``'s index-set canonicalisation hooks on / off (``cases_vllm.index_set_hooks``)."""
        import io
        if on and i in self._iset_specs and i not in self._iset:
            lay, bufs = self._iset_specs[i]
            handles, hooked = self.cv.index_set_hooks(lay, bufs, {k: {"writers": []} for k in bufs}, self.lc,
                                                      log=io.StringIO())
            self._iset[i] = handles
        elif not on and i in self._iset:
            for h in self._iset.pop(i):
                h.remove()

    def target_canon(self, on):
        self._canon(self.veh.L, on)

    @property
    def canonicalised_layers(self):
        return sorted(self._iset_specs)

    def _kv_layout(self, modules, specs, configs=None):
        return self.lc.vllm_resolve_kv_layout(self.veh.vcfg, [m.get_attn_backend() for m in modules], specs, configs)

    def alloc(self, width, n_max):
        """Fresh zeroed caches for ``width`` sequences of up to ``n_max`` tokens: sequence i owns compact blocks
        [i * bps, (i + 1) * bps) of each cache (bps = ceil(n_max / block size)), one extra block unused."""
        import torch
        from vllm.v1.kv_cache_interface import KVCacheTensor, compute_layout_strides, create_kv_cache_views
        self.free()
        for c in self.caches:
            bps = (int(n_max) + c.bs - 1) // c.bs
            nb = int(width) * bps + 1     # the extra block is block 0, vLLM's null block (below)
            # one layer's tensor placed as the engine core's planner places it (kv_cache_planning: the padded page,
            # the layout's strides -- e.g. K/V-outermost for ROCM_ATTN, block-outermost for the DeepSeek-V4 caches)
            page = int(c.spec.page_size_bytes)
            align = c.spec.get_block_stride_alignment() if hasattr(c.spec, "get_block_stride_alignment") else 1
            padded = -(-page // max(1, int(align))) * max(1, int(align))
            fixed_bs = padded if (self.layout.is_block_outermost or padded != page) else None
            lstride, bstride, *_ = compute_layout_strides(c.spec, nb, 1, self.layout,
                                                          fixed_strides=(None, fixed_bs, None, None, None))
            size = nb * padded
            raw = torch.zeros(size, dtype=torch.int8, device=self.device)
            t = KVCacheTensor(size=size, layers=[c.name], layer_stride=lstride, block_stride=bstride)
            view = create_kv_cache_views(raw, c.spec, nb, self.layout, t)[0]
            if getattr(c.group, "kernel_block_size", None) is not None:   # as bind_kv_caches
                view = c.group.map_kv_cache_to_kernel_blocks(view)
            self.cv.bind_cache(c.module, view)
            c.raw, c.view = raw, view
            # sequences own blocks 1.. ; block 0 is NULL_BLOCK_ID (never allocated by vLLM's block pool;
            # the Mamba-style state kernels treat a state index 0 as a null row and skip it)
            c.bt = torch.arange(1, int(width) * bps + 1, dtype=torch.int32, device=self.device).view(int(width), bps)

    def free(self):
        import torch
        for c in self.caches:
            for k in ("raw", "view", "bt"):
                c.__dict__.pop(k, None)
            try:
                self.cv.bind_cache(c.module, torch.empty(0, device=self.device))
            except Exception:
                c.module.kv_cache = torch.empty(0, device=self.device)

    def metadata(self, starts, qlens):
        """({cache: metadata}, {cache: slot mapping}, positions) of one call: sequence r already holds ``starts[r]``
        tokens and adds ``qlens[r]`` (all >= 2: a prefill chunk; all 1: a decode step), as the worker's
        ``build_attn_metadata`` builds them (token-unit slots, per-token positions, exact seq_lens)."""
        import numpy as np
        import torch
        from vllm.v1.attention.backend import CommonAttentionMetadata
        R = len(starts)
        q = [int(x) for x in qlens]
        lens = [int(s) + int(x) for s, x in zip(starts, q)]
        T = sum(q)
        qsl = torch.tensor([0] + list(np.cumsum(q)), dtype=torch.int32)
        sl_cpu = torch.tensor(lens, dtype=torch.int32)
        pos = torch.cat([torch.arange(int(s), int(s) + x, dtype=torch.int64) for s, x in zip(starts, q)])
        pos_dev, qsl_dev, sl_dev = pos.to(self.device), qsl.to(self.device), sl_cpu.to(self.device)
        md, slots, t2r = {}, {}, None
        for c in self.caches:
            if c.slots:
                blk = torch.cat([c.bt[r].long()[torch.arange(int(s), int(s) + x, device=self.device) // c.bs]
                                 for r, (s, x) in enumerate(zip(starts, q))])
                slot = blk * c.bs + pos_dev % c.bs
            else:
                slot = torch.full((T,), self.cv.PAD_SLOT_ID, dtype=torch.int64, device=self.device)
            cm = self.cv.common_metadata(CommonAttentionMetadata, dict(
                query_start_loc=qsl_dev, query_start_loc_cpu=qsl, seq_lens=sl_dev, seq_lens_cpu_upper_bound=sl_cpu,
                num_reqs=R, num_actual_tokens=T, max_query_len=max(q), max_seq_len=max(lens),
                block_table_tensor=c.bt, slot_mapping=slot, causal=True, positions=pos_dev,
                is_prefilling=torch.tensor([x > 1 for x in q], dtype=torch.bool),
                req_idx=np.arange(R, dtype=np.int32), _token_to_req_indices_cache=t2r))
            md[c.name] = c.group.build_metadata(cm)
            if not hasattr(md[c.name], "block_table") and not hasattr(md[c.name], "_mk_common"):
                try:     # the recorder reads a state cache's block table / seq_lens here
                    md[c.name]._mk_common = cm
                except Exception:
                    pass
            t2r = getattr(cm, "_token_to_req_indices_cache", None)
            slots[c.name] = slot
        return md, slots, pos_dev

    def run(self, ids, starts):
        """One forward of the truncated model (embedding .. layer L) on ``ids`` ([R] tensors, sequence r's new
        tokens at positions starts[r] ..)."""
        import torch
        from vllm.config import set_current_vllm_config
        from vllm.forward_context import set_forward_context
        q = [int(x.numel()) for x in ids]
        if len(set(q)) != 1 or (q[0] == 1) != all(x == 1 for x in q):
            raise PrefixError(f"one call mixes query lengths {q}")
        md, slots, pos = self.metadata(starts, q)
        input_ids = torch.cat([x.reshape(-1) for x in ids]).to(device=self.device, dtype=torch.int32)
        with set_current_vllm_config(self.veh.vcfg), torch.no_grad():
            with set_forward_context(md, self.veh.vcfg, num_tokens=sum(q), slot_mapping=slots):
                try:
                    self.veh.model(input_ids, pos)
                except _Stop:
                    pass

    def close(self):
        self.free()
        for i in list(self._iset):
            self._canon(i, False)
        if self._stop is not None:
            self._stop.remove()
            self._stop = None


def chunks(n, cap):
    """[(a, b)) chunks covering [0, n) of at most ``cap`` tokens, none of exactly 1 token (a 1-token call is a decode
    row for the builders' split)."""
    cap = max(2, int(cap))
    out, a = [], 0
    while a < n:
        b = min(n, a + cap)
        if n - b == 1:              # one token would be left: this chunk stops one earlier, or (cap 2) takes it
            b = b - 1 if b - a > 2 else n
        out.append((a, b))
        a = b
    return out


# ---------------------------------------------------------------------------------------------------------
# token sources
# ---------------------------------------------------------------------------------------------------------

_TOK = {}
_TOKENIZERS = {}
_SHUF = {}


def _tokenizer(model_dir):
    if model_dir not in _TOKENIZERS:
        from transformers import AutoTokenizer
        _TOKENIZERS[model_dir] = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    return _TOKENIZERS[model_dir]


def text_tokens(model_dir):
    """The built-in text through the model's own tokenizer (no special tokens)."""
    if model_dir not in _TOK:
        tok = _tokenizer(model_dir)
        ids = tok(TEXT, add_special_tokens=False)["input_ids"]
        if len(ids) < 64:
            raise PrefixError(f"{model_dir}: the tokenizer gave {len(ids)} tokens for the built-in text")
        _TOK[model_dir] = ids
    return _TOK[model_dir]


def shuffled_text_stream(model_dir, n, seed=TEXT_SHUFFLE_SEED):
    """The ``cycle_shuffle`` stream (int64 tensor, at least ``n`` tokens): cycle c = TEXT's sentences permuted by
    ``torch.randperm`` seeded with ``seed + c``, joined by single spaces plus a trailing space, tokenised as one string
    (no special tokens); cycles concatenated. Deterministic in (tokenizer, seed); extended on demand."""
    import torch
    key = (model_dir, int(seed))
    st = _SHUF.setdefault(key, {"ids": [], "cycles": 0})
    if len(st["ids"]) < int(n):
        sents = text_sentences()
        tok = _tokenizer(model_dir)
        while len(st["ids"]) < int(n):
            c = st["cycles"]
            perm = torch.randperm(len(sents), generator=torch.Generator(device="cpu").manual_seed(int(seed) + c)).tolist()
            ids = tok(" ".join(sents[i] for i in perm) + " ", add_special_tokens=False)["input_ids"]
            if len(ids) < 64:
                raise PrefixError(f"{model_dir}: the tokenizer gave {len(ids)} tokens for a cycle of the built-in text")
            st["ids"].extend(ids)
            st["cycles"] = c + 1
    return torch.tensor(st["ids"][:int(n)], dtype=torch.int64)


def token_ids(src, seed, width, n, *, vocab=None, model_dir=None):
    """[width, n] int64 token ids of one case: ``random_ids`` -- uniform in [lo, hi) (default the capture's prompt
    range [1000, 30000), clipped to the vocabulary), one stream per sequence; ``text`` -- the built-in text as one
    continuous stream, each sequence a window of ``n`` consecutive tokens from a seeded offset in [0, the token count of
    TEXT) (its history, then its decode tokens: consecutive text). The stream is ``src.order``'s: ``cycle_shuffle``
    (R2, the manifest default since) = ``shuffled_text_stream`` (every cycle a seeded sentence permutation); absent /
    ``cycle`` (a pre-R2 manifest) = TEXT tokenised once and cycled token by token, exactly as before. A recorded
    ``sha256`` must be this file's TEXT's, a recorded ``split`` this file's TEXT_SPLIT. Deterministic in (src, seed);
    the same on every rank."""
    import torch
    src = dict(src or {"kind": "random_ids"})
    kind = src.get("kind") or "random_ids"
    g = torch.Generator(device="cpu").manual_seed(int(seed) % (2 ** 62))
    if kind == "random_ids":
        lo, hi = int(src.get("lo", TOKEN_LO)), int(src.get("hi", TOKEN_HI))
        if vocab:
            hi = min(hi, int(vocab))
        if hi <= lo:
            raise PrefixError(f"random_ids range [{lo}, {hi}) is empty (vocab {vocab})")
        return torch.randint(lo, hi, (int(width), int(n)), generator=g, dtype=torch.int64)
    if kind == "text":
        if src.get("sha256") and src["sha256"] != TEXT_SHA256:
            raise PrefixError(f"the manifest's text sha256 {str(src['sha256'])[:16]}.. is not this prefix_live's built-in "
                              f"TEXT ({TEXT_SHA256[:16]}..): regenerate the manifest (ut_manifest.py --input-source prefix)")
        order = src.get("order") or "cycle"
        if order not in TEXT_ORDERS:
            raise PrefixError(f"the manifest's text order {order!r} is not one of this prefix_live's {TEXT_ORDERS}: "
                              "regenerate the manifest (ut_manifest.py --input-source prefix)")
        if order == "cycle_shuffle" and src.get("split", TEXT_SPLIT) != TEXT_SPLIT:
            raise PrefixError(f"the manifest's text split {src.get('split')!r} is not this prefix_live's {TEXT_SPLIT!r}: "
                              "regenerate the manifest (ut_manifest.py --input-source prefix)")
        toks = torch.tensor(text_tokens(model_dir), dtype=torch.int64)
        off = torch.randint(0, toks.numel(), (int(width),), generator=g)
        if order == "cycle_shuffle":
            stream = shuffled_text_stream(model_dir, int(off.max()) + int(n),
                                          int(src.get("shuffle_seed", TEXT_SHUFFLE_SEED)))
            return stream[off[:, None] + torch.arange(int(n))[None, :]]
        idx = (off[:, None] + torch.arange(int(n))[None, :]) % toks.numel()
        return toks[idx]
    raise PrefixError(f"unknown token source {kind!r} (have {TOKEN_KINDS})")


# ---------------------------------------------------------------------------------------------------------
# generation: an in-process capture on the prefix vehicle
# ---------------------------------------------------------------------------------------------------------

def manifest_cases(man):
    """[(case, seed)] in reference order (``synth_ref.centered_step_indices`` order)."""
    return [(c, int(s)) for c in man.get("layer_cases") or [] for s in (c.get("seeds") or [man.get("seed", 0)])]


def generate(veh, meta, man, *, log=None):
    """The live reference (capture schema) of the manifest's cases on this rank: per case fresh caches, the token
    history prefilled through layers 0..L, then the case's decode steps recorded on layer L."""
    import torch
    lc = _load("layer_capture")
    log = log or (lambda s: print(f"[prefix_live] {s}", flush=True))
    eng = Engine(veh)
    src = (man.get("inputs") or {}).get("tokens") or {"kind": "random_ids"}
    vocab = getattr(veh.vcfg.model_config.hf_text_config, "vocab_size", None)
    cases = manifest_cases(man)
    total = sum(int(c["steps"]) for c, _ in cases)
    # tokens per prefill call: the manifest's (kv.prefill_chunk), else the engine's max_num_batched_tokens (the server's
    # chunking); CHUNK_ENV overrides it for a probe (development only)
    chunk = int(os.environ.get(CHUNK_ENV) or (man.get("kv") or {}).get("prefill_chunk") or eng.mnbt)
    chunk = min(chunk, eng.mnbt)
    ext = lc.kv_window_extra()
    ext.attach(veh.layer, veh.vcfg)
    bnd = meta.get("stage_boundaries_captured") or None
    rec = lc.BoundaryRecorder(veh.layer, boundaries=bnd, max_steps=total, extra=ext, byte_budget="0",
                              case_byte_limit="0", name=target_of(meta), index=veh.L)
    timing = []
    try:
        for case, seed in cases:
            w, ctx, steps = int(case["width"]), int(case["ctx"]), int(case["steps"])
            ids = token_ids(src, seed, w, ctx + steps, vocab=vocab, model_dir=veh.model_dir)
            t0 = time.time()
            eng.alloc(w, ctx + steps)
            for a, b in chunks(ctx, chunk // w):
                eng.run([ids[i, a:b] for i in range(w)], [a] * w)
            torch.cuda.synchronize(veh.device)
            t1 = time.time()
            eng.target_canon(False)     # the recorder canonicalises layer L's index sets itself (and records it)
            rec.install()
            try:
                for t in range(steps):
                    eng.run([ids[i, ctx + t:ctx + t + 1] for i in range(w)], [ctx + t] * w)
                torch.cuda.synchronize(veh.device)
            finally:
                rec.remove()
                eng.target_canon(True)
            timing.append({"sig": case["sig"], "seed": seed, "prefill_s": round(t1 - t0, 2),
                           "decode_s": round(time.time() - t1, 2), "tokens": w * ctx})
            log(f"case {case['sig']} seed {seed}: prefill {w}x{ctx} tokens {t1 - t0:.1f}s, {steps} steps "
                f"{time.time() - t1:.1f}s")
    finally:
        eng.close()
    ref = rec.payload()
    if len(ref["steps"]) != total:
        raise PrefixError(f"layer {veh.L} recorded {len(ref['steps'])} steps of {total}")
    if ref.get("skipped"):
        raise PrefixError(f"the recorder skipped tensors: {sorted(ref['skipped'])[:4]}")
    bad = [i for i, s in enumerate(ref["steps"]) if (s.get("extra") or {}).get("_error")
           or any(isinstance(e, dict) and e.get("_error") for e in (s.get("extra") or {}).get("kv_caches") or [])]
    if bad:
        ex = ref["steps"][bad[0]].get("extra") or {}
        raise PrefixError(f"KV record errors on steps {bad[:6]}: {ex.get('_error') or [e.get('_error') for e in ex.get('kv_caches') or []]}")
    ref["_prefix"] = {"timing": timing, "tokens": src, "version": VERSION, "chunk": chunk,
                      "canonicalised_layers": eng.canonicalised_layers}
    return ref


# ---------------------------------------------------------------------------------------------------------
# a standalone TP runtime (development / acceptance tools; the harness uses LayerEnv.build's)
# ---------------------------------------------------------------------------------------------------------

def runtime_init(meta, rank, world):
    """What LayerEnv.build sets up before building a layer: default dtype, the task's VllmConfig (full model path),
    IR defaults, worker numerics, distributed runtime, workspace. Returns (vllm_config, cfg context, device).
    ``fw_vllm.runtime`` (the vLLM shim, fw_port B phase 2) with this function's differences from the harness leg:
    the rank's LOCAL_RANK device set first, ``meta.regime.engine``, bf16, the distributed runtime initialised
    unconditionally, the custom all-reduce on; the hooks are this task's ``cases_vllm`` names, as before."""
    cv = _load("cases_vllm")
    return cv._fw().runtime(meta, rank, world, engine=None, set_device=True, init_distributed_always=True,
                            default_dtype="bfloat16", custom_all_reduce=True, ir_defaults=cv._ir_defaults,
                            worker_numerics=cv._worker_numerics, init_workspace=cv.init_workspace)


def _free_port():
    """A rendezvous port below the ephemeral range (``mp_harness._free_port``: not handed to another socket between
    this probe and rank 0's bind)."""
    try:
        return _load("mp_harness")._free_port()
    except Exception:
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        p = s.getsockname()[1]
        s.close()
        return p


def spawn_ranks(task, sub_argv, *, timeout=3600):
    """Run ``prefix_live.py <sub_argv>`` on every TP rank of ``task`` (HIP_VISIBLE_DEVICES = the caller's, the
    task's regime env applied); returns the per-rank exit codes."""
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    tp = int(meta.get("tp") or 1)
    # PORT(D-9): OLD tp_group_lock.widen(task, tp) -> mk_ut/rank_exec.lease_group(meta) (the outer group: lease)
    lease, group = _load("mp_harness").lease_group(meta)
    vis = [str(g) for g in group] if group else \
        [x for x in os.environ.get("HIP_VISIBLE_DEVICES", "").split(",") if x.strip()]
    if len(vis) < tp:
        raise PrefixError(f"HIP_VISIBLE_DEVICES={os.environ.get('HIP_VISIBLE_DEVICES')!r}: need {tp} GPUs")
    env = dict(os.environ)
    env.update({k: str(v) for k, v in ((meta.get("regime") or {}).get("env") or {}).items()})
    env.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(_free_port()), WORLD_SIZE=str(tp),
               HIP_VISIBLE_DEVICES=",".join(vis[:tp]))
    env.pop("CUDA_VISIBLE_DEVICES", None)   # a vLLM import in this process copied the leader-only HIP list into it
    procs = []
    for r in range(tp):
        e = dict(env, RANK=str(r), LOCAL_RANK=str(r))
        procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__)] + list(sub_argv), env=e))
    t0, rcs = time.time(), [None] * tp
    while any(x is None for x in rcs):
        for i, p in enumerate(procs):
            if rcs[i] is None:
                rcs[i] = p.poll()
        if any(x not in (None, 0) for x in rcs) or time.time() - t0 > timeout:
            for p in procs:
                if p.poll() is None:
                    p.kill()
            break
        time.sleep(1)
    rcs = [p.wait() for p in procs]
    if lease is not None:
        lease.release()
    return rcs


FD_ENV = "MK_PREFIX_FD"
CHUNK_ENV = "MK_PREFIX_CHUNK"


def fetch_weights(task, timeout=3600):
    """{rank: payload} (CPU tensors, ``dump_layer_weights`` format) of the task's layer L from the CHECKPOINT, built
    by the task's TP rank processes (target vehicles; GPU: the caller holds the leader's GPU lock, as for
    ``synth_ref build``) and handed over in memory through one pipe per rank -- never a file. What a CPU consumer of a
    ``weights_source: checkpoint`` task (Contract's ``Session.weights``, ``freeze_layer generate``'s router tie)
    reads instead of ``layer_weights/rank{r}.pt``."""
    import io
    import threading
    import torch
    task = os.path.abspath(task)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    tp = int(meta.get("tp") or 1)
    # PORT(D-9): OLD tp_group_lock.widen(task, tp) -> mk_ut/rank_exec.lease_group(meta) (the outer group: lease)
    try:
        lease, group = _load("mp_harness").lease_group(meta)
    except Exception as exc:
        raise PrefixError(f"{task}: weights_source checkpoint: the layer weights are rebuilt from the checkpoint on the "
                          f"task's {tp} GPUs (no weight dump exists); run this under the GPU lock (gpu_lock.sh <leader>, "
                          f"MK_TP_GROUPS): {exc}") from exc
    vis = [str(g) for g in group] if group else \
        [x for x in os.environ.get("HIP_VISIBLE_DEVICES", "").split(",") if x.strip()]
    if len(vis) < tp:
        raise PrefixError(f"{task}: weights_source checkpoint needs {tp} GPUs (HIP_VISIBLE_DEVICES="
                          f"{os.environ.get('HIP_VISIBLE_DEVICES')!r}); run under the GPU lock")
    env = dict(os.environ)
    env.update({k: str(v) for k, v in ((meta.get("regime") or {}).get("env") or {}).items()})
    env.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(_free_port()), WORLD_SIZE=str(tp),
               HIP_VISIBLE_DEVICES=",".join(vis[:tp]))
    env.pop("CUDA_VISIBLE_DEVICES", None)   # a vLLM import in this process copied the leader-only HIP list into it
    import tempfile
    procs, bufs, readers, errs = [], {}, [], []
    try:
        for r in range(tp):
            rfd, wfd = os.pipe()
            e = dict(env, RANK=str(r), LOCAL_RANK=str(r), **{FD_ENV: str(wfd)})
            err = tempfile.TemporaryFile()     # anonymous: the worker's log, never its weights
            errs.append(err)
            procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__), "fetch-weights", "--task", task,
                                           "--rank-worker"], env=e, pass_fds=(wfd,), stdout=err, stderr=err))
            os.close(wfd)

            def read(fd=rfd, r=r):
                chunks = []
                with os.fdopen(fd, "rb") as fh:
                    for c in iter(lambda: fh.read(1 << 24), b""):
                        chunks.append(c)
                bufs[r] = b"".join(chunks)
            th = threading.Thread(target=read, daemon=True)
            th.start()
            readers.append(th)
        t0 = time.time()
        for p in procs:
            p.wait(timeout=max(1, timeout - (time.time() - t0)))
        for th in readers:
            th.join(timeout=60)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
        if lease is not None:
            lease.release()
    rcs = [p.returncode for p in procs]
    tails = []
    for r, err in enumerate(errs):
        try:
            err.seek(0)
            txt = err.read().decode(errors="replace")
            err.close()
        except (OSError, ValueError):
            txt = ""
        sys.stderr.write(txt)                       # as before: the worker output reaches the caller's log
        if rcs[r]:
            tails.append(f"[fetch-weights rank {r}] " + " | ".join(txt.strip().splitlines()[-12:]))
    if any(rcs) or len(bufs) != tp or not all(bufs.get(r) for r in range(tp)):
        raise PrefixError(f"{task}: fetching the checkpoint weights failed (rank exit codes {rcs})"
                          + ("".join("\n" + t for t in tails) if tails else ""))
    return {r: torch.load(io.BytesIO(bufs[r]), map_location="cpu", weights_only=False) for r in range(tp)}


def _rank_fetch_weights(a):
    import io
    import torch
    task = os.path.abspath(a.task)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    _cfg, _ctx, dev = runtime_init(meta, rank, world)
    p, _ctor, _index, _info = weights_for(meta, dev, task=task)
    cpu = {k: ({n: t.detach().cpu() for n, t in v.items()} if isinstance(v, dict) else v) for k, v in p.items()}
    del p
    buf = io.BytesIO()
    torch.save(cpu, buf)
    data = buf.getbuffer()
    fd = int(os.environ[FD_ENV])
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    import torch.distributed as dist
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


def dev_manifest(meta, tokens="text", contexts=None, steps=7, seed=0):
    """A minimal prefix manifest from the task's buckets x widths (development tool; ut_manifest.generate is the
    product's)."""
    cases, k = [], 0
    for w in meta.get("widths") or [1]:
        for c in contexts or meta.get("context_buckets") or []:
            cases.append({"sig": f"w{int(w)}_ctx{int(c)}", "regime": "decode", "width": int(w), "ctx": int(c),
                          "steps": int(steps), "seeds": [int(seed) + k], "roles": ["timing", "correctness"]})
            k += 1
    return {"schema": "mk.ut_manifest/1", "input_source": "prefix", "seed": int(seed), "layer_cases": cases,
            "inputs": {"tokens": text_source() if tokens == "text" else {"kind": tokens}}}


def _rank_gen(a):
    import torch
    task = os.path.abspath(a.task)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    man = _json(a.manifest) if a.manifest else dev_manifest(meta, a.tokens, [int(x) for x in a.contexts.split(",")]
                                                            if a.contexts else None)
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    _cfg, _ctx, dev = runtime_init(meta, rank, world)
    t0 = time.time()
    veh = build_vehicle(meta, mode="prefix", device=dev)
    t1 = time.time()
    ref = generate(veh, meta, man)
    t2 = time.time()
    os.makedirs(a.out, exist_ok=True)
    torch.save(ref, os.path.join(a.out, f"ref.rank{rank}.pt"))
    info = {"rank": rank, "vehicle_s": round(t1 - t0, 2), "vehicle": veh.seconds, "generate_s": round(t2 - t1, 2),
            "timing": ref["_prefix"]["timing"], "n_steps": len(ref["steps"]), "manifest": man,
            "max_mem_gib": round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2)}
    with open(os.path.join(a.out, f"gen.rank{rank}.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print(f"[prefix_live] rank {rank}: generated {len(ref['steps'])} steps vehicle {t1 - t0:.1f}s generate {t2 - t1:.1f}s",
          flush=True)
    veh.free()
    import torch.distributed as dist
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


def _rank_context(a):
    """PORT (MKFIX7) development check (GPU, the task's TP ranks): ``context_groups`` of the task and the entries
    ``fw_vllm.context_metadata`` publishes for decode steps at the task's max_context N and N + 1 (one and two
    requests), written to ``--out``/context.rank{r}.json."""
    task = os.path.abspath(a.task)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    _cfg, _ctx, dev = runtime_init(meta, rank, world)
    t0 = time.time()
    groups, seen, _keep = context_groups(meta, dev, task=task)
    fw = _load("fw_vllm")
    n = int(a.n)
    steps = {}
    for sl in ([n], [n + 1], [n - 3, n], [1025]):
        md = fw.context_metadata(groups, sl, 1, dev) if groups else {}
        steps[",".join(map(str, sl))] = {k: [type(v).__name__, getattr(v, "max_seq_len", None)] for k, v in md.items()}
    info = {"rank": rank, "seconds": round(time.time() - t0, 2), "groups": [g.name for g in groups],
            "candidates": seen, "steps": steps}
    os.makedirs(a.out, exist_ok=True)
    _write_json(os.path.join(a.out, f"context.rank{rank}.json"), info)
    print(f"[prefix_live] rank {rank}: context groups {[g.name for g in groups]} ({len(seen)} candidates)", flush=True)
    import torch.distributed as dist
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("gen", help="development: generate the live reference standalone into --out (ref.rank{r}.pt)")
    p.add_argument("--task", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--manifest", default=None)
    p.add_argument("--tokens", default="text", choices=TOKEN_KINDS, help="text (the default) | random_ids")
    p.add_argument("--contexts", default=None, help="comma list (default: meta.context_buckets)")
    p.add_argument("--rank-worker", action="store_true", help=argparse.SUPPRESS)
    p = sub.add_parser("fetch-weights", help=argparse.SUPPRESS)
    p.add_argument("--task", required=True)
    p.add_argument("--rank-worker", action="store_true")
    p = sub.add_parser("context", help="development (PORT (MKFIX7)): the deployment's context entries of --task (GPU)")
    p.add_argument("--task", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", required=True, help="max_context N: entries are built at N and N + 1")
    p.add_argument("--rank-worker", action="store_true", help=argparse.SUPPRESS)
    p = sub.add_parser("checkpoint")
    p.add_argument("--task", required=True)
    p.add_argument("--sha", action="store_true", help="hash every shard (slow)")
    a = ap.parse_args(argv)
    if a.cmd == "gen":
        if a.rank_worker:
            return _rank_gen(a)
        meta = _json(os.path.join(a.task, "meta.json"), {}) or {}
        pruned_model(meta, build=True)
        argv2 = ["gen", "--task", a.task, "--out", a.out, "--tokens", a.tokens, "--rank-worker"]
        argv2 += ["--manifest", a.manifest] if a.manifest else []
        argv2 += ["--contexts", a.contexts] if a.contexts else []
        rcs = spawn_ranks(os.path.abspath(a.task), argv2)
        print(f"PREFIX_GEN: {'PASS' if all(x == 0 for x in rcs) else 'FAIL'} exit={rcs}")
        return 0 if all(x == 0 for x in rcs) else 1
    if a.cmd == "context":      # PORT (MKFIX7) development check
        if a.rank_worker:
            return _rank_context(a)
        rcs = spawn_ranks(os.path.abspath(a.task), ["context", "--task", a.task, "--out", a.out, "--n", a.n,
                                                    "--rank-worker"])
        print(f"PREFIX_CONTEXT: {'PASS' if all(x == 0 for x in rcs) else 'FAIL'} exit={rcs}")
        return 0 if all(x == 0 for x in rcs) else 1
    if a.cmd == "fetch-weights":
        if a.rank_worker:
            return _rank_fetch_weights(a)
        w = fetch_weights(a.task)
        print(json.dumps({r: {k: len(v) for k, v in p.items() if isinstance(v, dict)} for r, p in w.items()}))
        return 0
    if a.cmd == "checkpoint":
        meta = _json(os.path.join(a.task, "meta.json"), {}) or {}
        model_dir, k = pruned_model(meta, build=True)
        print(json.dumps(checkpoint_facts(meta, model_dir, k, sha=a.sha), indent=1))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
