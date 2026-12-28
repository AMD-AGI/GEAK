# ported from: kernel_workflow/layer/scripts/prefix_live_sglang.py @044c6464; changes: siblings from hooks/, synth_ref / mp_harness from <task>/mk_ut/ via _mk_path; tp_group_lock.widen -> rank_exec.lease_group (D-9); identity_problems reads <task>/hooks/; reference_io/ summary write dropped (U-L4, PORT). Otherwise byte-identical method code (layer/examples, NOT judge: the judge never imports it).
"""Prefix-live UT-lite for SGLang layers (U11): the layer under test inside SGLang's own ``TpModelWorker`` holding the
deployed model truncated after layer L+1 with CHECKPOINT weights, its inputs and KV history produced by the model's
own prefix layers -- no inference server, no dumped tensor (kernel-ut references/layer-ut.md, SGLang, experimental).

The SGLang counterpart of ``prefix_live.py`` (vendored next to it in an SGLang prefix task; its framework-free helpers
are reused: token sources, prefill chunking, the checkpoint pin, the manifest's cases). SGLang makes this simpler than
vLLM: ``cases_sglang.LayerEnv.build`` already runs a real ``TpModelWorker`` on the model's config truncated to
``L + 2`` layers (layer L+1 exists so layer L's FFN all-reduce is deferred to the next layer exactly as deployed);
for ``input_source: prefix`` the worker loads the pruned checkpoint (``load_format=auto``: SGLang's own loader and
``process_weights_after_loading``) instead of dummy weights:

* **every leg**: layer L is the worker's own, loaded from the checkpoint; a candidate layer class gets that layer's
  tensors in memory (``layer_payload``) through the strict ``restore_layer_weights``.
* **the generator** (``synth_ref build``'s native pool, ``MK_UT_LITE_GENERATE=1``): per manifest case, seeded token ids
  (``prefix_live.token_ids``) are PREFILLED through embedding + layers 0..L with SGLang's own EXTEND batches (chunks of
  the server's ``chunked_prefill_size``; every layer writes its own KV history into the worker's pool), then the case's
  decode steps run through the same model with ``layer_capture_sglang.SglRecorder`` (+ ``kv_window_extra`` + the
  index-set tracker) on layer L: the reference has the capture's normalized schema. Layer L+1's forward pre-hook stops
  each call (nothing after layer L's output is needed). The batches are run by the worker's own eager path
  (``ModelRunner._forward_raw``: eager-batch preparation, the eager runner's static buffers, backend metadata).

Nothing here writes a tensor to disk; the live reference is cached by ``synth_ref`` (its prefix key includes the
manifest, whose ``generator.sglang`` names this file's version and the SGLang files' sha256).

CLI (development / acceptance; run in the SGLang image, the task's TP ranks)::

  prefix_live_sglang.py checkpoint --task T [--sha]            prune (MK_PRUNE_CACHE) + the checkpoint facts (json)
  prefix_live_sglang.py gen --task T --out DIR                 S2: a live reference standalone (ref.rank{r}.pt; the
                                                               token source is the task manifest's inputs.tokens)
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__":
    # run as a script from a task dir: that dir holds the harness's unittest.py shim (see prefix_live.py)
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != HERE]
VERSION = "1"
SCRIPT = "prefix_live_sglang.py"
# what an SGLang live reference is a function of besides synth_ref's own prefix key (which hashes the vLLM generator
# files only): named in the manifest (``generator.sglang``), so the cache key changes with them
IDENTITY_FILES = (SCRIPT, "cases_sglang.py", "layer_capture_sglang.py")
# How the PREFIX layers' (0..L-1) MoE is run (layer L always runs the deployed kernel as is):
#   topk_split -- the deployed aiter fused MoE once per routed expert slot (topk 1, stage-1 split-K off), the k slot
#                 outputs summed in fp32 in slot order: a deterministic run of the same kernel. aiter's own top-k combine
#                 is a bf16 atomic add whose order varies run to run (and its decode split-K an fp32 atomic): two
#                 generations' layer-L inputs then differ by ~2% and router flips make the reference irreproducible
#                 (s2/rand/repro_*: MoE branch RMS ratio up to 1.14 > synth_ref.REPRO_STAT_BAND 1.05).
#   native     -- as deployed (development: S2's server comparison).
PREFIX_MOE_MODES = ("topk_split", "native")
PREFIX_MOE_DEFAULT = "topk_split"
# Which aiter path the prefix's topk-1 calls (topk_split) take (``generator.sglang.prefix_moe_prefill``, W7):
#   aiter_default -- whatever aiter's stage choice picks. Above 32 tokens (every prefill chunk) its default heuristics
#                    (no tuned row for topk 1) take the 1-stage asm kernel (gfx942 per_1x128:
#                    fmoe_fp8_blockscale_g1u1), whose grid splits inter_dim into sub_GU tiles (inter 512 / 256 = 2
#                    workgroups per sorted block) that atomically add their down-projection partials into the bf16
#                    output: order-dependent, so the prefix PREFILL was not deterministic (W7 measured: the prefix
#                    layers' mlp.experts output of the 1024-token prefill differs between generations with identical
#                    inputs; a router near-tie downstream then moves layer L's decode inputs). The decode calls (one
#                    token) take aiter's 2-stage CK path and were deterministic. A manifest WITHOUT the field (every
#                    task frozen before W7) means this mode: its reference is generated exactly as before.
#   two_stage     -- a topk-1 prefix call whose stage choice is the 1-stage kernel gets the metadata aiter selects for
#                    one token instead: the 2-stage CK path the prefix decode calls already take (stage-1 split-K off
#                    by AITER_KSPLIT=1; stage 2 adds each routed row's full-K product once into the zeroed buffer, so
#                    with topk 1 no element sees two adds). The same deployed CK MoE kernels, deterministic at every
#                    prefill size. Layer L (always the deployed call) and every non-prefix call are untouched.
#                    Plainly: the prefix prefill runs aiter's ONE-TOKEN 2-stage configuration (per_1x128: block_m 16,
#                    ksplit 1, its default CK kernel names) at every M (up to the chunk size), not the configuration
#                    aiter would pick for a 2-stage call at that M (block_m 64 above 32 tokens) -- the small-batch
#                    kernels the server runs for <= 32 tokens, at prefill size. Equally accurate vs fp32 (W7 probe3:
#                    rel RMS 0.04307 vs 0.04308), but not bitwise any deployed prefill. A one-token selection that is
#                    1-stage or split-K (ksplit > 1, e.g. a tuned row) is refused, never used.
# New SGLang prefix manifests (``identity``) record two_stage; the generator reads the field, never a default of its own.
PREFIX_MOE_PREFILL_MODES = ("aiter_default", "two_stage")
PREFIX_MOE_PREFILL_LEGACY = "aiter_default"     # the meaning of a manifest without the field
PREFIX_MOE_PREFILL_NEW = "two_stage"            # what identity() records for a new Freeze
_PREFILL_MARK = "PREFIX_MOE_PREFILL_MODES"      # a generator file that knows the field (identity's source check)

# Internal SGLang names read here (tests/test_frameworks_sglang_image.py asserts each exists).
SGLANG_READS = {
    "sglang.srt.model_executor.forward_batch_info": ["ForwardBatch", "ForwardMode.EXTEND", "ForwardMode.DECODE",
                                                     "compute_position",
                                                     "ForwardBatch._init_num_token_non_padded"],
    "sglang.srt.model_executor.model_runner": ["ModelRunner._forward_raw", "ModelRunner.init_cuda_graphs"],
    # the runner's KV index owner (fw_sglang.kv_index_owner): RunnerIds (newer SGLang) or, before it,
    # ModelRunner.kv_index_translator (KVIndexTranslator.own_plan -> KVLocPlan.bind, as ForwardBatch.init_new binds)
    "sglang.srt.mem_cache.kv.alloc.runner_ids": [("RunnerIds.own_plan",
                                                  "sglang.srt.mem_cache.kv_index_translator:KVIndexTranslator.own_plan")],
    "sglang.srt.mem_cache.kv.alloc.iteration_ids": [("IterationIds.bind",
                                                     "sglang.srt.mem_cache.kv_loc_plan:KVLocPlan.bind")],
    "sglang.srt.mem_cache.allocator.swa": ["SWATokenToKVPoolAllocator.alloc", "SWATokenToKVPoolAllocator.free"],
    "sglang.srt.runtime_context": ["get_schedule"],
    "sglang.srt.layers.moe.moe_runner.aiter": ["AiterRunnerCore.run", "AiterRunnerOutput", "AiterRunnerInput"],
}

# Optional ForwardBatch fields the generator passes only where they exist (an optional probe: never missing).
SGLANG_READS_PROBE_FB = {
    "sglang.srt.model_executor.forward_batch_info": [("ForwardBatch.extend_is_final_cpu", None)],
}


def _fb_has_field(cls, name):
    """Whether ``ForwardBatch`` (a dataclass) declares field ``name`` (capability probe, never a version check)."""
    import dataclasses
    if dataclasses.is_dataclass(cls):
        return name in {f.name for f in dataclasses.fields(cls)}
    return hasattr(cls, name)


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
    """A sibling module of this file by path, loaded once (stdlib-only at import: prefix_live, prune_checkpoint)."""
    if name not in _MODS:
        spec = importlib.util.spec_from_file_location(f"_pls_{name}", _mk_path(HERE, name))  # PORT
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _MODS[name] = m
    return _MODS[name]


def _pl():
    return _load("prefix_live")


PrefixError = _pl().PrefixError


def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=str)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------------
# the checkpoint cut (no torch)
# ---------------------------------------------------------------------------------------------------------

def keep_layers(cfg, index):
    """Decoder layers the SGLang vehicle keeps: ``prune_checkpoint.keep_for_layer`` (every per-layer list value
    covered) and at least ``index + 2`` -- layer L+1 must exist, else layer L is SGLang's last stage and completes its
    FFN all-reduce inside the layer."""
    return max(int(_load("prune_checkpoint").keep_for_layer(cfg, int(index))), int(index) + 2)


def pruned_model(meta, *, build=True):
    """(pruned dir, K) of an SGLang task: the checkpoint cut to ``keep_layers`` (cache ``MK_PRUNE_CACHE``). ``build``
    False: only resolve an existing one."""
    pc, pl = _load("prune_checkpoint"), _pl()
    model = os.path.abspath(meta["model_path"])
    cfg = _json(os.path.join(model, "config.json"))
    if cfg is None:
        raise PrefixError(f"{model}: no config.json (meta.model_path)")
    k = keep_layers(cfg, pl.layer_of(meta))
    if build:
        info = pc.prune(model, k, pl.prune_cache_dir(), log=sys.stderr)
        return info["model_dir"], k
    name = f"{os.path.basename(model.rstrip('/'))}_L{k}_{pc.cache_key(model, k, False)}"
    out = os.path.join(pl.prune_cache_dir(), name)
    if not os.path.isfile(os.path.join(out, ".prune_done.json")):
        raise PrefixError(f"no pruned checkpoint {out} (run `prefix_live_sglang.py checkpoint --task <task>`, "
                          f"MK_PRUNE_CACHE={pl.prune_cache_dir()})")
    return out, k


def pinned_model(meta, task):
    """The pruned checkpoint of a task, checked against its pin (``prefix_live.check_checkpoint``: name, index /
    config sha, shard sizes; the full sha256 is verify_freeze's static check)."""
    model_dir, k = pruned_model(meta, build=False)
    if task:
        bad = _pl().check_checkpoint(task, meta, model_dir)
        if bad:
            raise PrefixError(f"{task}: the pruned checkpoint does not match facts/{_pl().CKPT_FACT}.json: "
                              + "; ".join(bad[:4]))
    return model_dir, k


def _knows_prefill_field(src_dir):
    """Whether the generator file in ``src_dir`` reads ``prefix_moe_prefill`` (an older vendored copy ignores it, so a
    manifest must not claim it)."""
    try:
        with open(os.path.join(src_dir, SCRIPT)) as fh:
            return _PREFILL_MARK in fh.read()
    except OSError:
        return False


def identity(src_dir=HERE):
    """``generator.sglang`` of a prefix manifest: this generator's version and the sha256 of the SGLang files the live
    reference is a function of (synth_ref's prefix key hashes the vLLM generator files only), plus
    ``prefix_moe_prefill`` (PREFIX_MOE_PREFILL_NEW) when ``src_dir``'s generator file knows the field."""
    out = {"script": SCRIPT, "version": VERSION, "prefix_moe": PREFIX_MOE_DEFAULT,
           "files": {f: _sha_file(os.path.join(src_dir, f)) for f in IDENTITY_FILES
                     if os.path.isfile(os.path.join(src_dir, f))}}
    if _knows_prefill_field(src_dir):
        out["prefix_moe_prefill"] = PREFIX_MOE_PREFILL_NEW
    return out


def prefill_mode(man):
    """``generator.sglang.prefix_moe_prefill`` of a manifest (absent: PREFIX_MOE_PREFILL_LEGACY, the pre-W7 path);
    PrefixError for an unknown value or for two_stage without the topk_split prefix MoE it applies to."""
    want = ((man or {}).get("generator") or {}).get("sglang") or {}
    mode = want.get("prefix_moe_prefill", PREFIX_MOE_PREFILL_LEGACY)
    if mode not in PREFIX_MOE_PREFILL_MODES:
        raise PrefixError(f"manifest generator.sglang.prefix_moe_prefill {mode!r} not in {PREFIX_MOE_PREFILL_MODES}")
    if mode != PREFIX_MOE_PREFILL_LEGACY and (want.get("prefix_moe") or PREFIX_MOE_DEFAULT) != "topk_split":
        raise PrefixError(f"manifest generator.sglang.prefix_moe_prefill {mode!r} needs prefix_moe 'topk_split' "
                          f"(got {want.get('prefix_moe')!r})")
    return mode


def identity_problems(task, man):
    """Problems of an SGLang prefix task's manifest identity against its vendored files ([] when they match)."""
    task = os.path.join(task, "hooks")     # PORT: the generator files live in <task>/hooks/
    want = ((man or {}).get("generator") or {}).get("sglang")
    if not isinstance(want, dict):
        return ["ut_manifest.json generator.sglang is missing (an SGLang prefix manifest names its generator files)"]
    out = []
    if want.get("version") != VERSION:
        out.append(f"manifest generator.sglang.version {want.get('version')!r} != vendored {SCRIPT} {VERSION!r}")
    if want.get("prefix_moe", PREFIX_MOE_DEFAULT) not in PREFIX_MOE_MODES:
        out.append(f"manifest generator.sglang.prefix_moe {want.get('prefix_moe')!r} not in {PREFIX_MOE_MODES}")
    if "prefix_moe_prefill" in want:
        try:
            prefill_mode(man)
        except PrefixError as exc:
            out.append(str(exc))
        if not _knows_prefill_field(task):
            out.append(f"manifest generator.sglang.prefix_moe_prefill is set but the vendored {SCRIPT} does not read it")
    have = identity(task)["files"]
    for f in IDENTITY_FILES:
        if (want.get("files") or {}).get(f) != have.get(f):
            out.append(f"manifest generator.sglang.files[{f}] does not match the vendored {f}")
    return out


# ---------------------------------------------------------------------------------------------------------
# layer L's weights (in memory)
# ---------------------------------------------------------------------------------------------------------

def layer_payload(lc, layer):
    """``dump_layer_weights``' payload of ``layer`` in memory (tensors stay on the device) and its json index
    (``layer_weights/rank{r}.json`` format). ``lc``: the ``layer_capture`` module ``layer_capture_sglang`` configured
    (its deep walk skips SGLang's communicator objects -- ``prefix_live.payload`` loads an unfiltered copy)."""
    rec = lc._CTOR.get(id(layer)) or {}
    skipped, aliases = [], {}
    tattrs = {a: {} for a in lc.TENSOR_ATTRS}
    t = lc.layer_tensors(layer, skip_ids=rec.get("tensor_ids"), skipped=skipped, aliases=aliases, tensor_attrs=tattrs)
    p = {k: dict(v) for k, v in t.items()}
    cls = f"{type(layer).__module__}:{type(layer).__qualname__}"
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
    ctor = {"layer_class": cls, "extras": rec["extras"], "skipped_tensors": skipped} if rec.get("extras") else None
    return p, index, ctor


# ---------------------------------------------------------------------------------------------------------
# generation (GPU, inside cases_sglang.LayerEnv.build of a generator process)
# ---------------------------------------------------------------------------------------------------------

class _Stop(Exception):
    pass


@contextlib.contextmanager
def two_stage_choice(fm, stats):
    """While active, ``fm.get_2stage_cfgs`` (``fm`` = the ``aiter.fused_moe`` module; ``_fused_moe_impl`` /
    ``fused_moe_2stages`` look the name up at call time) answers a selection of the 1-stage kernel with the selection
    aiter makes for ONE token (its 2-stage CK path, the one the prefix decode calls take). ``stats``: a dict;
    ``forced`` counts the replaced selections, ``buckets`` the padded token counts they came from. A one-token
    selection that is itself 1-stage is refused (PrefixError): never a silent fallback to the order-dependent path."""
    orig = fm.get_2stage_cfgs

    def cfgs(token, *a, **k):
        md = orig(token, *a, **k)
        if not getattr(md, "run_1stage", False):
            return md
        md1 = orig(1, *a, **k)
        if getattr(md1, "run_1stage", False):
            raise PrefixError(f"prefix_moe_prefill two_stage: aiter selects its 1-stage kernel for one token too "
                              f"(padded M {token}): no 2-stage path to use")
        if int(getattr(md1, "ksplit", 0) or 0) > 1:
            raise PrefixError(f"prefix_moe_prefill two_stage: aiter's one-token 2-stage selection uses a split-K "
                              f"stage 1 (ksplit {md1.ksplit}; padded M {token}): its accumulation is order-dependent")
        stats["forced"] = int(stats.get("forced", 0)) + 1
        b = stats.setdefault("buckets", [])
        if int(token) not in b:
            b.append(int(token))
        return md1

    fm.get_2stage_cfgs = cfgs
    try:
        yield
    finally:
        fm.get_2stage_cfgs = orig


@contextlib.contextmanager
def deterministic_moe(gen, prefill=PREFIX_MOE_PREFILL_LEGACY):
    """While active, an aiter MoE call made inside a prefix layer (``gen.in_prefix``) runs ``topk_split`` (see
    PREFIX_MOE_MODES); any other call (layer L) is the deployed one, untouched. ``AITER_KSPLIT=1`` is set only around
    the topk-1 calls: aiter caches its kernel choice per (tokens, topk, ...) shape, so the deployed topk-k shapes keep
    the configuration they get without it. ``prefill`` (PREFIX_MOE_PREFILL_MODES): two_stage also keeps those prefix
    calls off aiter's 1-stage kernel (``two_stage_choice``; counted in ``gen.moe_forced``); aiter_default leaves the
    stage choice to aiter (the pre-W7 behaviour, byte for byte)."""
    import dataclasses
    from sglang.srt.layers.moe.moe_runner import aiter as A
    if prefill not in PREFIX_MOE_PREFILL_MODES:
        raise PrefixError(f"prefix_moe_prefill {prefill!r} not in {PREFIX_MOE_PREFILL_MODES}")
    orig = A.AiterRunnerCore.run
    if prefill == "two_stage":
        import aiter.fused_moe as FM
        stats = getattr(gen, "moe_forced", None)
        if stats is None:
            stats = {}
            gen.moe_forced = stats
        choice = lambda: two_stage_choice(FM, stats)      # noqa: E731
    else:
        choice = contextlib.nullcontext

    def run(core, runner_input, quant_info, running_state, hooks=None):
        if not gen.in_prefix:
            return orig(core, runner_input, quant_info, running_state, hooks)
        ids, w = runner_input.topk_ids, runner_input.topk_weights
        if core.config.no_combine or runner_input.output is not None or ids.dim() != 2:
            raise PrefixError("prefix_moe topk_split: an aiter MoE call with no_combine / a staged output / "
                              f"topk ids {tuple(ids.shape)} (not a plain routed MoE): not supported")
        if ids.shape[1] == 1 or ids.shape[0] == 0:
            if prefill != "two_stage":
                return orig(core, runner_input, quant_info, running_state, hooks)
            old = os.environ.get("AITER_KSPLIT")
            os.environ["AITER_KSPLIT"] = "1"      # two_stage: the one-token selection must not be split-K either
            try:
                with choice():
                    return orig(core, runner_input, quant_info, running_state, hooks)
            finally:
                if old is None:
                    os.environ.pop("AITER_KSPLIT", None)
                else:
                    os.environ["AITER_KSPLIT"] = old
        acc, dtype = None, None
        old = os.environ.get("AITER_KSPLIT")
        os.environ["AITER_KSPLIT"] = "1"
        try:
            with choice():
                for k in range(int(ids.shape[1])):
                    ri = dataclasses.replace(runner_input, topk_ids=ids[:, k:k + 1].contiguous(),
                                             topk_weights=w[:, k:k + 1].contiguous())
                    o = orig(core, ri, quant_info, running_state, hooks).hidden_states
                    dtype = o.dtype
                    acc = o.float() if acc is None else acc.add_(o.float())     # a copy: the output buffer is reused
        finally:
            if old is None:
                os.environ.pop("AITER_KSPLIT", None)
            else:
                os.environ["AITER_KSPLIT"] = old
        gen.moe_calls += 1
        return A.AiterRunnerOutput(hidden_states=acc.to(dtype))

    A.AiterRunnerCore.run = run
    try:
        yield
    finally:
        A.AiterRunnerCore.run = orig


def server_chunk():
    """The chunked prefill size the scheduler of this process's published ServerArgs uses (<= 0: disabled)."""
    from sglang.srt.runtime_context import get_schedule
    v = get_schedule().chunked_prefill_size
    return int(v) if v is not None else 0


def _raise(*_a, **_k):
    raise _Stop()


class Generator:
    """The truncated model of one TP rank (``env``: a ``cases_sglang.LayerEnv`` whose worker loaded the checkpoint)
    run on token ids: EXTEND batches (prefill chunks) and DECODE batches over the worker's own pool, through
    ``ModelRunner._forward_raw`` (the server's eager path), stopped before layer L+1."""

    def __init__(self, env):
        import torch
        self.env, self.mr, self.torch = env, env.runner, torch
        self.lc, self.cv = env.lc, env.cv
        if getattr(self.mr, "eager_runner", None) is None:
            # the server's eager runner (its static batch buffers); with disable_cuda_graph no graph is captured
            self.mr.init_cuda_graphs()
        layers = self.mr.model.model.layers
        self.L = int(env.index)
        if len(layers) < self.L + 2:
            raise PrefixError(f"the worker's model has {len(layers)} layers; layer {self.L} needs its successor")
        self._stop = layers[self.L + 1].register_forward_pre_hook(_raise)
        # which layer is running (the prefix MoE mode applies to layers 0..L-1 only)
        self.in_prefix, self.moe_calls, self.moe_forced = False, 0, None
        self._where = [layers[i].register_forward_pre_hook(self._mark(i < self.L)) for i in range(self.L + 1)]
        # unordered index sets canonicalised after their writers in every layer 0..L (prefix_live.Engine's rule: the
        # constructor-supplied integer [rows, k] buffers); layer L's are off while the recorder (which canonicalises
        # them itself and records the evidence) is installed
        self._iset, self._iset_specs = {}, {}
        # DSA indexers' returned top-k in canonical order in every layer 0..L (the same rule on every leg:
        # layer_capture_sglang.canonical_indexer_hooks)
        self._ind_hooks = [h for i in range(self.L + 1) for h in env.lcs.canonical_indexer_hooks(layers[i])]
        for i in range(self.L + 1):
            rec = self.lc._CTOR.get(id(layers[i])) or {}
            bufs = {k: v for k, v in (rec.get("tensors") or {}).items() if self.lc.is_index_buffer(v)}
            if bufs:
                self._iset_specs[i] = (layers[i], bufs)
                self._canon(i, True)

    def _mark(self, prefix):
        def hook(*_a, **_k):
            self.in_prefix = prefix
        return hook

    def _canon(self, i, on):
        if on and i in self._iset_specs and i not in self._iset:
            lay, bufs = self._iset_specs[i]
            self._iset[i], _ = self.cv.index_set_hooks(lay, bufs, {k: {"writers": []} for k in bufs}, self.lc,
                                                       log=io.StringIO())
        elif not on and i in self._iset:
            for h in self._iset.pop(i):
                h.remove()

    @property
    def canonicalised_layers(self):
        return sorted(self._iset_specs)

    def close(self):
        for i in list(self._iset):
            self._canon(i, False)
        for h in self._where:
            h.remove()
        self._where = []
        for h in getattr(self, "_ind_hooks", []):
            h.remove()
        self._ind_hooks = []
        if self._stop is not None:
            self._stop.remove()
            self._stop = None

    # -- batches ------------------------------------------------------------------------------------

    def _bind(self, fb):
        import fw_sglang
        owner = fw_sglang.kv_index_owner(self.mr)             # RunnerIds, or the older KVIndexTranslator
        owner.own_plan(fb).bind(fb, owner)                    # ForwardBatch.init_new's binding
        fb._init_num_token_non_padded(device=self.env.device, is_draft_worker=False)
        return fb

    def extend_batch(self, rows, ids, toks, start, q):
        """EXTEND: sequence r (request row ``rows[r]``, pool ids ``ids[r]``, tokens ``toks[r]``) already holds
        ``start`` tokens and adds ``q``."""
        torch = self.torch
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode, compute_position
        dev, n = self.env.device, len(rows)
        seq = [int(start) + int(q)] * n
        sl = torch.tensor(seq, dtype=torch.int64, device=dev)
        # extend_is_final_cpu (newer SGLang: per-request "this chunk is the request's last"); an older ForwardBatch has
        # no such field and reads finality from contains_last_prefill_chunk alone (declared probe, SGLANG_READS_PROBE_FB)
        final = {"extend_is_final_cpu": [True] * n} if _fb_has_field(ForwardBatch, "extend_is_final_cpu") else {}
        fb = ForwardBatch(
            forward_mode=ForwardMode.EXTEND, batch_size=n,
            input_ids=torch.cat([t[start:start + q] for t in toks]).to(dev, torch.int64),
            req_pool_indices=torch.tensor(rows, dtype=torch.int64, device=dev),
            req_pool_indices_cpu=torch.tensor(rows, dtype=torch.int64),
            seq_lens=sl, seq_lens_cpu=sl.cpu(), orig_seq_lens=sl.to(torch.int32),
            out_cache_loc=torch.cat([x[start:start + q] for x in ids]).to(dev, torch.int64),
            seq_lens_sum=int(sum(seq)), return_logprob=False, is_extend_in_batch=True,
            contains_last_prefill_chunk=True,
            spec_algorithm=self.mr.spec_algorithm, global_forward_mode=ForwardMode.EXTEND, **final)
        self._bind(fb)
        fb.extend_seq_lens = torch.tensor([int(q)] * n, dtype=torch.int32, device=dev)
        fb.extend_prefix_lens = torch.tensor([int(start)] * n, dtype=torch.int32, device=dev)
        fb.extend_seq_lens_cpu, fb.extend_prefix_lens_cpu = [int(q)] * n, [int(start)] * n
        fb.extend_num_tokens = int(q) * n
        fb.positions, fb.extend_start_loc = compute_position(self.mr.prefill_attention_backend_str,
                                                             fb.extend_prefix_lens, fb.extend_seq_lens,
                                                             fb.extend_num_tokens)
        return fb

    def decode_batch(self, rows, ids, toks, n_len):
        """DECODE: every sequence at length ``n_len`` (its new token at position n_len - 1)."""
        torch = self.torch
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
        dev, n = self.env.device, len(rows)
        sl = torch.tensor([int(n_len)] * n, dtype=torch.int64, device=dev)
        fb = ForwardBatch(
            forward_mode=ForwardMode.DECODE, batch_size=n,
            input_ids=torch.stack([t[n_len - 1] for t in toks]).to(dev, torch.int64),
            req_pool_indices=torch.tensor(rows, dtype=torch.int64, device=dev),
            seq_lens=sl, seq_lens_cpu=sl.cpu(), orig_seq_lens=sl.to(torch.int32),
            out_cache_loc=torch.stack([x[n_len - 1] for x in ids]).to(dev, torch.int64),
            seq_lens_sum=int(n_len) * n, return_logprob=False, positions=(sl - 1).clamp(min=0),
            spec_algorithm=self.mr.spec_algorithm, global_forward_mode=ForwardMode.DECODE)
        return self._bind(fb)

    def run(self, fb):
        """One forward of the truncated model through the worker's eager path, stopped before layer L+1."""
        with self.torch.no_grad():
            try:
                self.mr._forward_raw(fb, None)
            except _Stop:
                pass
            finally:
                self.in_prefix = False

    # -- one manifest ---------------------------------------------------------------------------------

    def generate(self, meta, man, *, log=None, model_dir=None):
        """The live reference (capture schema) of the manifest's cases on this rank: per case the token history
        prefilled through layers 0..L in the worker's pool, then the case's decode steps recorded on layer L."""
        env = self.env
        pl, lcs = _pl(), env.lcs
        log = log or (lambda s: print(f"[prefix_live_sglang] {s}", flush=True))
        src = dict((man.get("inputs") or {}).get("tokens") or {"kind": "random_ids"})
        moe_mode = str((((man.get("generator") or {}).get("sglang") or {}).get("prefix_moe")) or PREFIX_MOE_DEFAULT)
        if moe_mode not in PREFIX_MOE_MODES:
            raise PrefixError(f"manifest generator.sglang.prefix_moe {moe_mode!r} not in {PREFIX_MOE_MODES}")
        prefill = prefill_mode(man)
        vocab = getattr(self.mr.model_config.hf_config, "vocab_size", None)
        cases = pl.manifest_cases(man)
        total = sum(int(c["steps"]) for c, _ in cases)
        # tokens per prefill call: the manifest's (kv.prefill_chunk), else the server's chunked prefill size as SGLang
        # resolves it (the scheduler's ``get_schedule().chunked_prefill_size``: the raw ServerArgs field stays None
        # when a hook declares the default, e.g. 16384 on a >=160 GB GPU); MK_PREFIX_CHUNK overrides (development)
        sa_chunk = server_chunk()
        chunk = int(os.environ.get(pl.CHUNK_ENV) or (man.get("kv") or {}).get("prefill_chunk") or sa_chunk or 0)
        if sa_chunk > 0:
            chunk = min(chunk, sa_chunk) if chunk > 0 else sa_chunk
        if chunk <= 0:
            raise PrefixError(f"no prefill chunk size (manifest kv.prefill_chunk, the server's chunked_prefill_size "
                              f"{sa_chunk}): SGLang prefills a request in one forward only with chunked prefill "
                              "disabled; refusing to guess")
        rec = lcs.SglRecorder(env.layer, boundaries=meta.get("stage_boundaries_captured") or None, max_steps=total,
                              extra=lcs.kv_window_extra(), byte_budget="0", case_byte_limit="0",
                              name=pl.target_of(meta), index=self.L)
        timing = []
        if moe_mode != "topk_split":
            moe_ctx = contextlib.nullcontext()
        elif prefill == PREFIX_MOE_PREFILL_LEGACY:
            moe_ctx = deterministic_moe(self)               # the pre-W7 call, unchanged
        else:
            moe_ctx = deterministic_moe(self, prefill)
        with moe_ctx:
            self._cases(cases, src, vocab, chunk, rec, timing, log, model_dir)
        ref = rec.payload()
        if len(ref["steps"]) != total:
            raise PrefixError(f"layer {self.L} recorded {len(ref['steps'])} steps of {total}")
        if ref.get("skipped"):
            raise PrefixError(f"the recorder skipped tensors: {sorted(ref['skipped'])[:4]}")
        bad = [i for i, s in enumerate(ref["steps"]) if (s.get("extra") or {}).get("_error")]
        if bad:
            raise PrefixError(f"KV record errors on steps {bad[:6]}: {(ref['steps'][bad[0]].get('extra') or {}).get('_error')}")
        ref["_prefix"] = {"timing": timing, "tokens": src, "version": VERSION, "chunk": chunk, "prefix_moe": moe_mode,
                          "prefix_moe_calls": self.moe_calls, "canonicalised_layers": self.canonicalised_layers}
        if getattr(self, "_ind_hooks", None):
            ref["_prefix"]["indexer_topk_rule"] = self.lc.INDEX_SET_RULE
        if prefill != PREFIX_MOE_PREFILL_LEGACY:
            # only when the manifest sets the field: a pre-W7 manifest's facts keep their keys
            ref["_prefix"]["prefix_moe_prefill"] = prefill
            ref["_prefix"]["prefix_moe_forced"] = dict(self.moe_forced or {})
        return ref

    def _cases(self, cases, src, vocab, chunk, rec, timing, log, model_dir):
        torch, env, pl = self.torch, self.env, _pl()
        for case, seed in cases:
            w, ctx, steps = int(case["width"]), int(case["ctx"]), int(case["steps"])
            toks = pl.token_ids(src, seed, w, ctx + steps, vocab=vocab, model_dir=model_dir)
            toks = [toks[i] for i in range(w)]
            ids = [env._alloc_tokens(ctx + steps) for _ in range(w)]
            rows = [env._req_row() for _ in range(w)]
            try:
                for r, x in zip(rows, ids):
                    env.r2t.req_to_token[r, :x.shape[0]] = x.to(env.r2t.req_to_token.dtype)
                t0 = time.time()
                for a, b in pl.chunks(ctx, max(2, chunk // w)):
                    self.run(self.extend_batch(rows, ids, toks, a, b - a))
                torch.cuda.synchronize(env.device)
                t1 = time.time()
                self._canon(self.L, False)
                rec.install()
                try:
                    for t in range(steps):
                        self.run(self.decode_batch(rows, ids, toks, ctx + t + 1))
                    torch.cuda.synchronize(env.device)
                finally:
                    rec.remove()
                    self._canon(self.L, True)
            finally:
                for x in ids:
                    env.alloc.free(x)
                env.release_req_rows(rows)
            timing.append({"sig": case["sig"], "seed": seed, "prefill_s": round(t1 - t0, 2),
                           "decode_s": round(time.time() - t1, 2), "tokens": w * ctx})
            log(f"case {case['sig']} seed {seed}: prefill {w}x{ctx} tokens {t1 - t0:.1f}s, {steps} steps "
                f"{time.time() - t1:.1f}s")


FACTS_ENV = "MK_PREFIX_FACTS"     # prefix_live's: "1" (Freeze's capture slot only) -> the in-process facts are written


def generate_for(env, task, meta, rank, *, model_dir=None, k=None):
    """The generator path of ``cases_sglang.LayerEnv.build``: the live reference of the task's manifest on this rank
    (saved to the synth_ref cache). With ``MK_PREFIX_FACTS=1`` (Freeze) also the facts only this process can see:
    ``layer_weights/rank{r}.json`` (the loaded tensors' index, no tensor), ``layer_weights/ctor.json`` (rank 0) and
    ``facts/prefix_rank{r}.json`` (timings, memory); PORT (MKUT8): OLD also wrote ``reference_io/rank{r}.json`` (U-L4:
    no longer). Returns (ref, info)."""
    import torch
    sr = _load("synth_ref")
    task = os.path.abspath(task)
    man = sr.manifest(task)
    t0 = time.time()
    gen = Generator(env)
    try:
        ref = gen.generate(meta, man, model_dir=model_dir)
    finally:
        gen.close()
    t1 = time.time()
    timing = ref.pop("_prefix", {})
    _p, index, ctor = layer_payload(env.lc, env.layer)
    del _p
    info = {"rank": int(rank), "framework": "sglang", "generator": SCRIPT, "version": VERSION,
            "worker_s": (getattr(env, "prefix_info", None) or {}).get("worker_s"), "generate_s": round(t1 - t0, 2),
            "cases": timing.get("timing"), "model_dir": model_dir, "keep_layers": k,
            "prefill_chunk": timing.get("chunk"), "canonicalised_layers": timing.get("canonicalised_layers"),
            "prefix_moe": timing.get("prefix_moe"), "prefix_moe_calls": timing.get("prefix_moe_calls"),
            **({"prefix_moe_prefill": timing["prefix_moe_prefill"],
                "prefix_moe_forced": timing.get("prefix_moe_forced")} if "prefix_moe_prefill" in timing else {}),
            "index": int(env.index), "n_steps": len(ref["steps"]),
            "max_mem_gib": round(torch.cuda.max_memory_allocated(env.device) / 2 ** 30, 2)}
    path = sr.save(task, rank, ref, meta)
    print(f"[prefix_live_sglang] rank {rank}: live reference {len(ref['steps'])} steps -> {path} "
          f"(generate {t1 - t0:.1f}s)", flush=True)
    if os.environ.get(FACTS_ENV) == "1":
        lc = env.lc
        _write_json(os.path.join(task, "layer_weights", f"rank{int(rank)}.json"), index)
        if ctor and int(rank) == 0:
            _write_json(os.path.join(task, "layer_weights", "ctor.json"), ctor)
        # PORT (MKUT8): no reference_io/rank<r>.json summary here (U-L4: a hook never writes reference_io/; the
        # judge needs none); MK_PREFIX_FACTS=1 (set by facts_writer.capture_writes_facts in the capture
        # only) writes layer_weights/ + facts/prefix_rank*.json, which plan_controls / router_spec read.
        del lc
        _write_json(os.path.join(task, "facts", f"prefix_rank{int(rank)}.json"), info)
    return ref, info


# ---------------------------------------------------------------------------------------------------------
# standalone tools (development / acceptance): a TP rank set that builds the LayerEnv of the task
# ---------------------------------------------------------------------------------------------------------

def _cases_sglang():
    spec = importlib.util.spec_from_file_location("_pls_cases_sglang", os.path.join(HERE, "cases_sglang.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def _env_for(task, meta, rank, world, *, generate=False, need_ref=False):
    """A ``cases_sglang.LayerEnv`` of the task on this rank (native class), in prefix mode; ``generate`` forces
    the generator path into a scratch cache dir (``MK_UT_LITE_CACHE_DIR``, set by the caller); ``need_ref`` False: no
    reference is loaded (the weights only)."""
    cs = _cases_sglang()
    _mod, _name, layer_cls = _pl().native_class(_pl().target_of(meta))
    return cs.LayerEnv.build(task, meta, rank, world, layer_cls, prefix="",
                             engine=dict((meta.get("regime") or {}).get("engine") or {}),
                             generate=generate, need_ref=need_ref)


FD_ENV = "MK_PREFIX_FD"


def fetch_weights(task, timeout=3600):
    """{rank: payload} (CPU tensors, ``dump_layer_weights`` format) of an SGLang prefix task's layer L from the
    CHECKPOINT, built by the task's TP rank processes (SGLang workers, ``load_format=auto``; GPU: the caller holds the
    leader's GPU lock or a whole group) and handed over in memory through one pipe per rank -- never a file. The SGLang
    counterpart of ``prefix_live.fetch_weights`` (Contract's ``Session.weights``, ``freeze_layer generate``'s router tie)."""
    import subprocess
    import threading
    import torch
    task = os.path.abspath(task)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    tp = int(meta.get("tp") or 1)
    lease, group = None, None
    # PORT(D-9): OLD tp_group_lock.widen(task, tp) -> mk_ut/rank_exec.lease_group(meta) (the outer group: lease)
    tl_path = _mk_path(HERE, "mp_harness")
    if os.path.isfile(tl_path):
        try:
            lease, group = _load("mp_harness").lease_group(meta)
        except Exception as exc:  # noqa: BLE001
            raise PrefixError(f"{task}: weights_source checkpoint: the layer weights are rebuilt from the checkpoint on "
                              f"the task's {tp} GPUs (no weight dump exists); run this under the GPU lock "
                              f"(gpu_lock.sh <leader>, MK_TP_GROUPS): {exc}") from exc
    vis = [str(g) for g in group] if group else \
        [x for x in os.environ.get("HIP_VISIBLE_DEVICES", "").split(",") if x.strip()]
    if len(vis) < tp:
        if lease is not None:
            lease.release()
        raise PrefixError(f"{task}: weights_source checkpoint needs {tp} GPUs (HIP_VISIBLE_DEVICES="
                          f"{os.environ.get('HIP_VISIBLE_DEVICES')!r}); run under the GPU lock")
    env = dict(os.environ)
    env.update({k: str(v) for k, v in ((meta.get("regime") or {}).get("env") or {}).items()})
    env.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(_pl()._free_port()), WORLD_SIZE=str(tp),
               HIP_VISIBLE_DEVICES=",".join(vis[:tp]))
    env.pop("CUDA_VISIBLE_DEVICES", None)
    procs, bufs, readers = [], {}, []
    try:
        for r in range(tp):
            rfd, wfd = os.pipe()
            e = dict(env, RANK=str(r), LOCAL_RANK=str(r), **{FD_ENV: str(wfd)})
            procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__), "fetch-weights", "--task", task,
                                           "--rank-worker"], env=e, pass_fds=(wfd,), stdout=sys.stderr))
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
    if any(rcs) or len(bufs) != tp or not all(bufs.get(r) for r in range(tp)):
        raise PrefixError(f"{task}: fetching the checkpoint weights failed (rank exit codes {rcs})")
    return {r: torch.load(io.BytesIO(bufs[r]), map_location="cpu", weights_only=False) for r in range(tp)}


def _rank_fetch_weights(a):
    import torch
    task = os.path.abspath(a.task)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    env = _env_for(task, meta, rank, world)
    p, _index, _ctor = layer_payload(env.lc, env.layer)
    cpu = {k: ({n: t.detach().cpu() for n, t in v.items()} if isinstance(v, dict) else v) for k, v in p.items()}
    del p
    buf = io.BytesIO()
    torch.save(cpu, buf)
    with os.fdopen(int(os.environ[FD_ENV]), "wb") as fh:
        fh.write(buf.getbuffer())
    env.teardown()
    return 0


def _rank_gen(a):
    import torch
    task = os.path.abspath(a.task)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    os.environ[_load("synth_ref").CACHE_DIR_ENV] = os.path.abspath(a.out)
    t0 = time.time()
    env = _env_for(task, meta, rank, world, generate=True)
    t1 = time.time()
    os.makedirs(a.out, exist_ok=True)
    torch.save(env.ref, os.path.join(a.out, f"ref.rank{rank}.pt"))
    info = {"rank": rank, "build_s": round(t1 - t0, 2), "prefix_info": env.prefix_info,
            "n_steps": len(env.ref["steps"]), "max_mem_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
    with open(os.path.join(a.out, f"gen.rank{rank}.json"), "w") as fh:
        json.dump(info, fh, indent=1, default=str)
    print(f"[prefix_live_sglang] rank {rank}: generated {len(env.ref['steps'])} steps in {t1 - t0:.1f}s", flush=True)
    env.teardown()
    return 0


def spawn_ranks(task, sub_argv, *, timeout=7200, extra_env=None):
    """``prefix_live.spawn_ranks`` for this file (each rank runs ``prefix_live_sglang.py <sub_argv>``)."""
    import subprocess
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    tp = int(meta.get("tp") or 1)
    vis = [x for x in os.environ.get("HIP_VISIBLE_DEVICES", "").split(",") if x.strip()]
    if len(vis) < tp:
        raise PrefixError(f"HIP_VISIBLE_DEVICES={os.environ.get('HIP_VISIBLE_DEVICES')!r}: need {tp} GPUs")
    env = dict(os.environ)
    env.update({k: str(v) for k, v in ((meta.get("regime") or {}).get("env") or {}).items()})
    env.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(_pl()._free_port()), WORLD_SIZE=str(tp),
               HIP_VISIBLE_DEVICES=",".join(vis[:tp]), **(extra_env or {}))
    env.pop("CUDA_VISIBLE_DEVICES", None)
    procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__)] + list(sub_argv),
                              env=dict(env, RANK=str(r), LOCAL_RANK=str(r))) for r in range(tp)]
    t0, rcs = time.time(), [None] * tp
    while any(x is None for x in rcs):
        rcs = [p.poll() for p in procs]
        if any(x not in (None, 0) for x in rcs) or time.time() - t0 > timeout:
            for p in procs:
                if p.poll() is None:
                    p.kill()
            break
        time.sleep(1)
    return [p.wait() for p in procs]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("checkpoint")
    p.add_argument("--task", required=True)
    p.add_argument("--sha", action="store_true")
    p = sub.add_parser("gen")
    p.add_argument("--task", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rank-worker", action="store_true", help=argparse.SUPPRESS)
    p = sub.add_parser("fetch-weights", help=argparse.SUPPRESS)
    p.add_argument("--task", required=True)
    p.add_argument("--rank-worker", action="store_true")
    a = ap.parse_args(argv)
    task = os.path.abspath(a.task)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    if a.cmd == "checkpoint":
        model_dir, k = pruned_model(meta, build=True)
        print(json.dumps(_pl().checkpoint_facts(meta, model_dir, k, sha=a.sha), indent=1))
        return 0
    if a.cmd == "fetch-weights":
        if a.rank_worker:
            return _rank_fetch_weights(a)
        w = fetch_weights(task)
        print(json.dumps({r: {k: len(v) for k, v in p.items() if isinstance(v, dict)} for r, p in w.items()}))
        return 0
    if a.cmd == "gen":
        if a.rank_worker:
            return _rank_gen(a)
        rcs = spawn_ranks(task, ["gen", "--task", task, "--out", os.path.abspath(a.out), "--rank-worker"])
        print(f"PREFIX_GEN: {'PASS' if all(x == 0 for x in rcs) else 'FAIL'} exit={rcs}")
        return 0 if all(x == 0 for x in rcs) else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
