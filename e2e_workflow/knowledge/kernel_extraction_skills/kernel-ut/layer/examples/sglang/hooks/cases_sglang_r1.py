# ported from: kernel_workflow/layer/scripts/cases_sglang_r1.py @044c6464; changes: KNOWN_SHA = the ported files' sha256; the hook-module check reads <task>/layer_hooks.py (was cases.py) and the prelude names hooks/; pool_label accepts mk_ut/rank_exec.py serve (was mp_harness.py); manifest from <task>/cases.json (D-4). Otherwise byte-identical method code (layer/examples, NOT judge: the judge never imports it).
# PORT(MKFIX7) changes (cont.): GLM-I6 / GLM-I8 pool plan from the task's own plan (cases.json / SPEC / DecoderCases defaults), fail closed; inserted after r1's pool_plan, re-binding pool_need / pool_plan.
"""SGLang harness fix generation "r1": opt-in repairs of the pinned SGLang harness (dev_fix R1, track sgl).

Every SGLang harness file a frozen task vendors is byte-pinned (``verify_freeze.check_harness``; tests
``test_mt_frozen_bytes`` / ``test_sgl_dsv4_mt_frozen``), so the repairs below live in NEW files (``FILES``) that a NEW
task opts into; a task without them runs byte for byte as before. The repairs act by patching, in place and once per
process, the task's own loaded copies of the pinned modules at the points their callers resolve at call time
(module globals, class attributes); nothing pinned is edited and no other task is touched.

How a task opts in (the wiring lives in tools other tracks own; ``notes/cross_sgl.md``):
  * scaffold vendors ``FILES`` (SGLang tasks), pin / verify byte-check them like the other registries' files
    (``files_for`` below: the same contract as ``mt_cases.files_for`` / ``sgl_dsv4.files_for``);
  * ``meta.sgl_fix`` = ``meta_block()``;
  * the generated ``cases.py`` calls ``install(_D, cv)`` right after it loaded its harness module ``cv`` and before
    ``cv.DecoderCases(...)`` (``render_prelude``).
``install`` is idempotent, composes with every SGLang harness (plain ``cases_sglang``, ``cases_sglang_topk``,
``cases_sglang_mt``, ``cases_sglang_dsv4_mt``: they all sit on one ``cases_sglang`` module object) and refuses pinned
modules whose bytes it does not know (``KNOWN_SHA``).

Repairs (issue ids of dev_robust/results/*/ISSUES.md):
  MM-I10 / QW-I7  vehicle config: the worker is served the pruned checkpoint's own config.json (it already holds the
                  layer count K at every level) plus the DEPLOYED ``json_model_override_args`` (per-layer lists cut to
                  K exactly as ``prune_checkpoint.prune_config`` cuts them). The pinned harness replaced the deployed
                  override with a partial one of its own (lost on SGLang's dict sub-configs: MM-I10) and cut the
                  vehicle to L+2 layers even when ``keep_for_layer`` kept more (a hybrid layout's later kinds lost).
  DS-I9           DSPARK / DFLASH deployments: the vehicle keeps at least the target layer count SGLang's DFlash
                  draft-layer selection validates at worker setup (4 / num_loops).
  QW-I8           a linear-attention / state-cache layer under test (GDN, Mamba: ``RadixLinearAttention``) is refused
                  before any GPU work with the documented reason.
  QW-I4           hybrid (Mamba-style state) models: every prefix request row gets its own mamba state slot (bound,
                  cleared at its first prefill chunk, committed after every target_verify step accept-all,
                  released); unsupported pool features are refused (``fw_sglang_r1.StateBinder``).
  QW-I6           MRoPE models (``is_mrope_enabled``): the decoder layers get the [3, T] positions SGLang builds for
                  text (``positions.repeat(3, 1)``); the recorded / replayed positions stay [T].
  GLM-I6          KV pool request: an upper bound of every case family (eager 2 x sum(widths), the main sequence run,
                  a DSA layer's per-width runs at the largest context above the indexer top-k, fresh / KV-write, page
                  rounding), never below the pinned estimate.
  GLM-I8          a pool SGLang sized below the request (``min(profiled, max_total_tokens)`` next to other pools) fails
                  at setup as an out-of-memory (retried by verify_freeze), not mid-run as "KV pool has no N tokens".
  QW-I10          ``--enable-deterministic-inference``: SGLang's batch-invariant aten overrides are on only while the
                  model runs (deployed numerics), off for the harness's own statistics (stock aten).
  GLM-I4          a layer returning its own top-k (TOPK_OUT) on target_verify steps: the reference check counts
                  R x Q token rows, each bounded by its own length P_r + j + 1 (``topk_reference_problems``).
  GLM-I16         a first layer (residual None: its input is the complete, replicated embedding, as
                  ``cases_sglang.LayerEnv.stream_in`` itself treats it) gets the residual-stream baseline of its
                  ``decoder_residual`` comparison without a TP all-reduce (the pinned ``_stream_in`` summed the
                  replicated embedding TP times: a looser residual_out baseline at layer 0).
  DS-I10          an SGLang DeepSeek-V4 layer whose compress ratio is not 4 / 128 (ratio 0: SWA only) is refused before
                  the model loads (``dsv4_ratio_refusal``; freeze_layer init can call it too).
  DS-I12          an SGLang DSv4 layer built with the cross-layer fused mHC path (``use_fused_mhc_post_pre``: SGLang
                  20261126 turns it on on gfx942 too) is refused right after the worker builds the model, with the
                  arch-neutral reason (``fused_mhc_refusal``), in every pool, before any prefix generation.
  DS-I6           opt-in (``meta.sgl_fix.layer_only_pools``, DSv4 only): every pool that never generates (correctness,
                  timing, controls) builds a short stage ending at layer L (SGLang's pipeline-stage machinery,
                  [s, L+1)), each checked exactly against the capture's records; only the reference generator builds
                  the full prefix (section "DS-I6" below).

Stdlib only at import (freeze_layer, verify_freeze, facts and ut_manifest may import it); torch / SGLang lazily.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = "r1"
VERSION = "3"                     # 2: + DS-I12, DS-I6 (layer-only pools, opt-in); 3: + dev_gv F-4 / F-9 / F-10, GLM-I7
SCHEMA = "mk.sgl_fix/1"
META_KEY = "sgl_fix"
FILES = ("cases_sglang_r1.py", "fw_sglang_r1.py", "prefix_live_sglang_r1.py")
FIXES = ("MM-I10", "QW-I7", "DS-I9", "QW-I8", "QW-I4", "QW-I6", "GLM-I6", "GLM-I8", "QW-I10", "GLM-I4", "GLM-I16",
         "DS-I10", "DS-I12", "DS-I6", "GV-F4", "GV-F9", "GV-F10", "GLM-I7")
STAMP_KEY = "mk_sgl_fix"          # top-level key of a reference generated with these repairs
MARK = "_mk_sgl_fix"              # attribute set on every module object / class patched (idempotence)
TASK_MARK = "_mk_sgl_fix_task"    # the task a module object was installed for (one task per process)
SUBKEYS = ("text_config", "language_config", "llm_config")   # == prune_checkpoint._CONFIG_SUBKEYS
DFLASH_FAMILY = ("DSPARK", "DFLASH")                          # == fw_sglang_verify.DFLASH_FAMILY
DFLASH_MIN_TARGET_LAYERS = 4      # SGLang dflash_utils.build_target_layer_ids: num_target_layers >= 4
POOL_PAGE_PAD = 256               # tokens of page rounding per allocated row (largest SGLang page: DSv4 256)
POOL_MARGIN = 65536               # the pinned estimate's margin; also the slack the capacity check allows
FRESH_STEPS_BOUND = 70            # the pinned estimate's fresh / KV-write bound (FRESH_STEPS 66 + 4)
LINEAR_KINDS = ("linear_attention", "linear", "mamba", "mamba2", "gdn", "kda", "ssm", "gated_deltanet")
LAYER_KIND_KEYS = ("layer_types", "layers_block_type", "hybrid_layer_types")

# sha256 of the pinned modules this generation knows how to patch (the shas of test_mt_frozen_bytes /
# test_sgl_dsv4_mt_frozen); a task holding other bytes (a hand-edited or newer copy) is refused, never half-patched.
# PORT: the sha256 of the PORTED files of this hooks/ package (OLD: of the byte-pinned OLD files). install()
# refuses a module whose bytes are not listed (FixError 'bytes unknown'): after you adapt one of them,
# re-check the patch points of fw_sglang_r1 / prefix_live_sglang_r1 against it and put its new sha256 here.
KNOWN_SHA = {
    "cases_sglang.py": {"043566adf2ed228f5721160f5b263cf036974d2b7f5067423cc1fc1bb318af8c"},
    "fw_sglang.py": {"4b88fd6ed1fa29a27b82fb138efa36613fc7be62e2f56c6249a1de5c5bd8fb8a"},
    "prefix_live_sglang.py": {"d08454fcd6326958815375f43427fd21f319a471d09a036213c95b534f462d9d"},
    "layer_capture_sglang.py": {"97f94f093803b19c00f4a3b1e15bf09cc2cb10ee4de6637512d23fd7b9281fde"},
    "cases_sglang_topk.py": {"7948b968e5c156c094268fc53a3a8e97ea757108610711b5a5074bd34e178625"},
    "cases_sglang_mt.py": {"c867b396d75debedd7b65a60db01a8440a9ccb2b1267bb087434eb8045f3f8b1"},
    "cases_sglang_dsv4_mt.py": {"c0ec7aa81a43ed79cb4d39ac6bc4af4adf21ae8a8c567067a9a1ec74100f7df2"},   # PORT: the ported hooks/ copy (MKUT8 T05; r1 patch points unchanged)
}
# PORT (MKSLIM3-T1): the in-tree cases_sglang.py / cases_sglang_mt.py = the bytes above + the KV handles' mk_fields
# declarations (class attributes only; r1 patch points unchanged)
KNOWN_SHA["cases_sglang.py"].add("0ae01a3acb16a6ba41e7648bb8460afc6f9c9102718991205d201f8cc7e3c7dd")
KNOWN_SHA["cases_sglang_mt.py"].add("60ad64886c3cd23844a0947583dc70436ea7f56cd5183c7edfda004c3667b89d")


class FixError(RuntimeError):
    """A task / config this generation refuses (fail closed, with the reason)."""


# ---------------------------------------------------------------------------------------------------------------
# registry (the contract of mt_cases / sgl_dsv4 / topk_out: FILES, declared, files_for, identity)
# ---------------------------------------------------------------------------------------------------------------

def meta_block(layer_only_pools=False):
    """``meta.sgl_fix`` of a task that vendors this generation; ``layer_only_pools=True`` (SGLang DSv4 tasks only,
    DS-I6) adds the opt-in key (default: absent, the block is unchanged)."""
    b = {"schema": SCHEMA, "generation": GEN, "version": VERSION, "fixes": list(FIXES)}
    if layer_only_pools:
        b[LAYER_ONLY_KEY] = True
    return b


def declared(meta):
    b = (meta or {}).get(META_KEY)
    return isinstance(b, dict) and b.get("generation") == GEN


def files_for(meta, task=None):
    """The files a task vendors / pins / byte-checks for this generation: ``FILES`` when the meta declares it or the
    task already holds one of them (so a half-vendored task is reported, not silently run without repairs), else
    ``()`` (every task frozen before: unchanged)."""
    held = bool(task) and any(os.path.isfile(os.path.join(task, f)) for f in FILES)
    return FILES if (declared(meta) or held) else ()


def _sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def identity(src_dir=None):
    """``{"generation", "version", "files": {name: sha256}}`` of the files in ``src_dir`` (default: this dir)."""
    d = src_dir or HERE
    return {"generation": GEN, "version": VERSION,
            "files": {f: _sha(os.path.join(d, f)) for f in FILES if os.path.isfile(os.path.join(d, f))}}


def problems(meta, task):
    """Static problems of a task's opt-in: declared but files missing, files held but undeclared, a generation this
    module does not implement. [] for a task that neither declares nor holds the files."""
    out = []
    held = [f for f in FILES if os.path.isfile(os.path.join(task, f))]
    b = (meta or {}).get(META_KEY)
    if b is not None and not declared(meta):
        out.append(f"meta.{META_KEY} {b!r} is not generation {GEN!r} of this tree")
    if declared(meta) and len(held) != len(FILES):
        out.append(f"meta.{META_KEY} declared but the task holds {held} of {list(FILES)}")
    if held and not declared(meta):
        out.append(f"the task holds {held} but meta.{META_KEY} does not declare generation {GEN!r}")
    if declared(meta):
        out += layer_only_meta_problems(meta)
    # PORT: the hook module is <task>/layer_hooks.py (OLD: cases.py, D-1)
    if declared(meta) and os.path.isfile(os.path.join(task, "layer_hooks.py")):
        src = open(os.path.join(task, "layer_hooks.py")).read()
        if "cases_sglang_r1" not in src or ".install(" not in src:
            out.append("layer_hooks.py does not install the sgl_fix generation (render_prelude)")
    return out


def render_prelude():
    """The lines the generated ``cases.py`` runs after loading its harness module ``cv`` (``_D`` the task dir)."""
    # PORT: the prelude loads r1 from <task>/hooks/ (OLD: the task root)
    return ('import sys\n'
            '_R1 = importlib.util.spec_from_file_location("_csr1_cases_sglang_r1", os.path.join(_D, "hooks", "cases_sglang_r1.py"))\n'
            'r1 = importlib.util.module_from_spec(_R1)\n'
            'sys.modules[_R1.name] = r1\n'
            '_R1.loader.exec_module(r1)\n'
            'r1.install(_D, cv)\n')


def _sibling(name, task_dir=None):
    """``<name>.py`` of the task dir (else next to this file), loaded once per process under ``_csr1_<name>``."""
    d = task_dir if task_dir and os.path.isfile(os.path.join(task_dir, f"{name}.py")) else HERE
    path = os.path.realpath(os.path.join(d, f"{name}.py"))
    key = f"_csr1_{name}"
    m = sys.modules.get(key)
    if m is not None and os.path.realpath(getattr(m, "__file__", "") or "") == path:
        return m
    spec = importlib.util.spec_from_file_location(key, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(key, None)
        raise
    return mod


def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


# ---------------------------------------------------------------------------------------------------------------
# config levels (pure)
# ---------------------------------------------------------------------------------------------------------------

def levels(cfg):
    """[(name, dict)]: the config itself ("") and its text sub-configs (``SUBKEYS``)."""
    cfg = cfg if isinstance(cfg, dict) else {}
    return [("", cfg)] + [(s, cfg[s]) for s in SUBKEYS if isinstance(cfg.get(s), dict)]


def _per_layer_len(d, n):
    """== ``prune_checkpoint._per_layer_len``: n, or n + num_nextn_predict_layers."""
    extra = d.get("num_nextn_predict_layers")
    return {n} | ({n + extra} if isinstance(extra, int) and extra > 0 else set())


def num_layers(cfg):
    """The smallest integer ``num_hidden_layers`` of the config's levels (None when none has one)."""
    ns = [d["num_hidden_layers"] for _, d in levels(cfg)
          if isinstance(d.get("num_hidden_layers"), int) and not isinstance(d.get("num_hidden_layers"), bool)]
    return min(ns) if ns else None


# ---------------------------------------------------------------------------------------------------------------
# MM-I10 / QW-I7: the vehicle's json_model_override_args
# ---------------------------------------------------------------------------------------------------------------

def parse_override(value):
    """A deployed ``json_model_override_args`` (JSON string, dict, None / "" / "{}") as a dict; FixError otherwise."""
    if value is None or value == "" or value == {}:
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError as exc:
            raise FixError(f"deployed json_model_override_args is not JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise FixError(f"deployed json_model_override_args is not a JSON object: {type(value).__name__}")
    return json.loads(json.dumps(value))


def check_pruned_layers(pruned_cfg, k):
    """FixError unless every level of the pruned config.json that has an integer ``num_hidden_layers`` says ``k``
    (the pruned checkpoint must carry the vehicle's layer count itself: no override sets it)."""
    seen = False
    for name, d in levels(pruned_cfg):
        n = d.get("num_hidden_layers")
        if isinstance(n, int) and not isinstance(n, bool):
            seen = True
            if n != int(k):
                raise FixError(f"pruned config {name or '<top>'}.num_hidden_layers {n} != the vehicle's {k} layers")
    if not seen:
        raise FixError("pruned config.json has no integer num_hidden_layers")


def _nested_per_layer(d, lens, path=""):
    """The dotted path of the first list of a per-layer length (``lens``) nested anywhere in dict ``d``, else ""."""
    for key, v in d.items():
        here = f"{path}.{key}" if path else str(key)
        if isinstance(v, list) and len(v) in lens:
            return here
        if isinstance(v, dict):
            got = _nested_per_layer(v, lens, here)
            if got:
                return got
    return ""


def vehicle_override(pruned_cfg, k, deployed, src_cfg):
    """The vehicle's ``json_model_override_args`` (a JSON string): the DEPLOYED override, with every per-layer list it
    sets cut to ``k`` the way ``prune_checkpoint.prune_config`` cut the checkpoint (``v[:k] + v[n:]``); the layer count
    itself comes from the pruned config.json (checked: every level says ``k``). A deployed ``num_hidden_layers``
    equal to the source's is dropped (the pruned config already has K); a different one cannot be represented on the
    pruned vehicle and is refused. No deployed override: ``"{}"`` (SGLang's default: no override at all)."""
    check_pruned_layers(pruned_cfg, k)
    over = parse_override(deployed)
    src = dict(levels(src_cfg))
    top_n = (src.get("") or {}).get("num_hidden_layers")
    todo = [("", over)] + [(s, over[s]) for s in SUBKEYS if isinstance(over.get(s), dict)]
    for name, lvl in todo:
        s = src.get(name) or {}
        n = s.get("num_hidden_layers")
        if not isinstance(n, int) or isinstance(n, bool):     # a sub-level without its own count: the model's
            s = dict(src.get("") or {}, **s)
            n = top_n if isinstance(top_n, int) and not isinstance(top_n, bool) else num_layers(src_cfg)
        if "num_hidden_layers" in lvl:
            if lvl["num_hidden_layers"] != n:
                raise FixError(f"deployed json_model_override_args sets {name or '<top>'}.num_hidden_layers "
                               f"{lvl['num_hidden_layers']!r} (source {n!r}): not representable on the pruned vehicle")
            del lvl["num_hidden_layers"]
        if not isinstance(n, int) or isinstance(n, bool):
            continue
        lens = _per_layer_len(s, n)
        for key, v in list(lvl.items()):
            if isinstance(v, list) and len(v) in lens:
                lvl[key] = v[:int(k)] + v[n:]
            elif isinstance(v, dict) and key not in SUBKEYS and _nested_per_layer(v, lens):
                raise FixError(f"deployed json_model_override_args sets a per-layer list nested in "
                               f"{name + '.' if name else ''}{key} ({_nested_per_layer(v, lens)}): prune_config does "
                               "not cut nested lists (MM-I11), so the vehicle cannot hold it consistently: refused")
    for s in SUBKEYS:
        if s in over and over[s] == {}:
            del over[s]
    return json.dumps(over, sort_keys=True) if over else "{}"


# ---------------------------------------------------------------------------------------------------------------
# DS-I9: the vehicle's layer count under a DFlash-family speculative deployment
# ---------------------------------------------------------------------------------------------------------------

def spec_algorithm(engine):
    """The deployed speculative algorithm (upper case) of an engine kwargs dict, else ""."""
    v = (engine or {}).get("speculative_algorithm")
    return str(getattr(v, "name", None) or v or "").upper()


def _loops(cfg):
    for _, d in levels(cfg):
        v = d.get("num_loops")
        if isinstance(v, int) and not isinstance(v, bool) and v > 1:
            return v
    return 1


def draft_target_layer_ids(draft_cfg):
    """A DFlash draft config's explicit ``dflash_config.target_layer_ids`` (SGLang ``DFlashDraftConfig``), else None."""
    v = ((draft_cfg or {}).get("dflash_config") or {}).get("target_layer_ids") if isinstance(draft_cfg, dict) else None
    if isinstance(v, list) and v and all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in v):
        return [int(x) for x in v]
    return None


def spec_min_layers(spec_alg, src_cfg, draft_cfg=None):
    """Target layers the deployed speculative algorithm validates at worker setup: DSPARK / DFLASH ->
    ``ceil(4 / num_loops)`` (SGLang ``build_target_layer_ids``: num_target_layers = num_hidden_layers x num_loops >= 4),
    and, when the draft config names ``dflash_config.target_layer_ids``, enough layers to hold the largest
    (``resolve_target_layer_ids`` refuses an out-of-range id); any other -> 0."""
    if str(spec_alg or "").upper() not in DFLASH_FAMILY:
        return 0
    loops = _loops(src_cfg)
    need = -(-DFLASH_MIN_TARGET_LAYERS // loops)
    ids = draft_target_layer_ids(draft_cfg)
    if ids:
        need = max(need, max(ids) // loops + 1)
    return need


def draft_config(engine):
    """The deployed draft checkpoint's config.json (``speculative_draft_model_path``), else None."""
    d = (engine or {}).get("speculative_draft_model_path")
    if not d:
        return None
    return _json(os.path.join(str(d), "config.json"))


def vehicle_keep(base_keep, src_cfg, index, engine):
    """Layers the vehicle keeps: ``base_keep`` (``prefix_live_sglang.keep_layers``: keep_for_layer and >= L+2), raised
    to the speculative algorithm's minimum (``spec_min_layers``); FixError above the model's own layer count."""
    k = max(int(base_keep), spec_min_layers(spec_algorithm(engine), src_cfg, draft_config(engine)))
    n = num_layers(src_cfg)
    if n is not None and k > n:
        raise FixError(f"the vehicle of layer {index} needs {k} layers (speculative {spec_algorithm(engine)}), the "
                       f"model has {n}")
    return k


# ---------------------------------------------------------------------------------------------------------------
# QW-I8: linear-attention / state-cache layer kinds (refused on SGLang)
# ---------------------------------------------------------------------------------------------------------------

def layer_kind(cfg, i):
    """The config's per-layer kind of layer ``i`` (lower case) from a ``LAYER_KIND_KEYS`` list or a Nemotron-H style
    ``hybrid_override_pattern`` string ("M" -> mamba), else None."""
    for _, d in levels(cfg):
        for key in LAYER_KIND_KEYS:
            v = d.get(key)
            if isinstance(v, list) and 0 <= int(i) < len(v) and isinstance(v[int(i)], str):
                return v[int(i)].lower()
        for key in HYBRID_PATTERN_KEYS:
            v = d.get(key)
            if isinstance(v, str) and 0 <= int(i) < len(v):
                return "mamba" if v[int(i)] == "M" else f"pattern:{v[int(i)]}"
    return None


LINEAR_MODULES = ("RadixLinearAttention", "MambaBase", "MambaMixer", "MambaMixer1", "MambaMixer2",
                  "MiniCPMLightningMixer")
HYBRID_PATTERN_KEYS = ("hybrid_override_pattern",)   # Nemotron-H: one char per layer, "M" = Mamba


LINEAR_REFUSAL = ("SGLang: layer {i} is a linear-attention / state-cache layer ({kind}; RadixLinearAttention): its "
                  "decode history is a Mamba-style state, not a RadixAttention KV cache, and the SGLang layer UT does "
                  "not capture it -- refused (model_support.md section 3); freeze it on vLLM, or keep it native")


def linear_kind_refusal(cfg, index):
    """The refusal text when the config declares layer ``index`` a linear-attention / state-cache kind, else None."""
    kind = layer_kind(cfg, index)
    if kind is not None and any(kind == x or kind.startswith(x) for x in LINEAR_KINDS):
        return LINEAR_REFUSAL.format(i=int(index), kind=kind)
    return None


def linear_module_refusal(layer, index):
    """The refusal text when the built layer holds a module whose class (or a base) is a linear-attention /
    state-cache module (``RadixLinearAttention``, ``MambaBase``, ``*LinearAttention``), else None."""
    for m in layer.modules():
        for c in type(m).__mro__:
            n = c.__name__
            if n in LINEAR_MODULES or n.endswith("LinearAttention") or (n.startswith("Mamba") and "Mixer" in n):
                return LINEAR_REFUSAL.format(i=int(index), kind=n)
    return None


DSV4_RATIOS = (4, 128)            # == layer_capture_sglang_dsv4's modelled compress ratios


def dsv4_ratio_refusal(cfg, index):
    """The refusal text of an SGLang DeepSeek-V4 layer whose ``compress_ratios[index]`` is not a modelled ratio (the
    text ``layer_capture_sglang_dsv4.dsv4_cache_set`` raises at the GPU capture), else None (no list: not DSv4)."""
    for _, d in levels(cfg):
        v = d.get("compress_ratios")
        if isinstance(v, list) and 0 <= int(index) < len(v):
            r = v[int(index)]
            if r not in DSV4_RATIOS:
                return (f"SGLang DSv4 KV cache: layer {int(index)} compress_ratio {r} not in {list(DSV4_RATIOS)} "
                        "(only c4 / c128 layers modelled): refused (freeze this kind on vLLM)")
            return None
    return None


FUSED_MHC_REFUSAL = ("SGLang DSv4: layer {i}: cross-layer fused mHC (use_fused_mhc_post_pre: the layer takes "
                     "prev_residual / prev_post / prev_comb from the previous layer and defers its own mHC post; "
                     "SGLang enables it with SGLANG_USE_AITER on gfx95 and, from SGLang 20261126, on gfx942 too) is "
                     "not modelled by the layer harness: refused (run the DSv4 SGLang layer UT on the 5d9c W3 build, "
                     "or freeze this kind on vLLM)")


def fused_mhc_refusal(layer, model, index):
    """DS-I12: the refusal text when the built DSv4 ``layer`` (or its ``model``, the non-CUDA model-level switch)
    runs the cross-layer fused mHC path, else None. The capture refuses the same at its first recorded call
    (``layer_capture_sglang_dsv4``, text "fused mHC (gfx95)"); this names the path for every arch and refuses in every
    pool right after the worker built the model, before any prefix generation or case."""
    for obj in (layer, model):
        if obj is not None and bool(getattr(obj, "use_fused_mhc_post_pre", False)):
            return FUSED_MHC_REFUSAL.format(i=int(index))
    return None


# ---------------------------------------------------------------------------------------------------------------
# DS-I6: the layer-L-only DSv4 pool (opt-in: meta.sgl_fix.layer_only_pools)
# ---------------------------------------------------------------------------------------------------------------
#
# A DSv4 SGLang pool builds the whole pruned vehicle (K layers: weights, KV / compressor-state / index-K caches)
# and then runs only layer L on recorded inputs; at TP2 a DeepSeek-V4-Pro c4 pool is ~57 GB per GPU and verify keeps
# >= 4 pools alive (DS-I6: every control pool OOMs). A layer-only pool builds the same model with SGLang's own
# pipeline-stage machinery confined to a short stage [s, L+1) (pp size stays 1): ``make_layers`` puts
# ``PPMissingLayer`` stand-ins at every other index, ``load_weights`` skips their tensors, the DSv4 pool allocates the
# stage's caches only (indexed ``layer_id - start_layer``), the per-forward metadata is per ratio. Layer L is built by
# the same constructor, with the same global layer_id, prefix, config and quant config. ``s`` (``layer_only_stage``)
# keeps layer L's per-layer cache slots nonzero wherever the full-prefix pool's are (unified KV slot L - s >= 1 for
# L >= 1; index-K slot >= 1 for a c4 layer with an earlier c4 layer): a candidate that reads slot 0 of a per-layer cache
# list reads another layer's cache, as it would in the full pool (a should-FAIL candidate cannot pass by accident).
#
# Which pools: EVERY pool that never generates a prefix (``layer_only_label``: the correctness / timing pools
# ``native``, ``native_refs``, ``candidate``, the timing baseline ``perf_baseline``, the control pools ``ctl_*`` /
# ``task_*``), so all the pools a verdict compares run the same build; the reference generator (``synth_ref``: the
# capture and verify's repro builds), a process that is no pool rank, a generating process (``MK_UT_LITE_GENERATE=1``)
# and a build asked to generate stay full prefix; any other pool label is refused. Mixing the two builds inside one
# verify run is not allowed: the harness would read a full / layer-only difference as run-to-run noise
# (``meta.numerics.baseline_noise``, from which Contract raises ``layer_tol``) and as a nonzero control effect (a hollow
# below_tol task control would look caught).
#
# Equivalence with the full-prefix layer is checked exactly, not within a band: every layer-only pool compares, before
# any case, its build with the task's capture (the full-prefix pool's records, written by the r1 capture): the stage
# is exactly [s, L+1) with stand-ins at every other index (a missing or misplaced layer is refused), layer L's loaded
# tensors have the names / shapes / dtypes / strides of ``layer_weights/rank{r}.json`` AND the sha256 of their bytes
# recorded in ``facts/sgl_fix_layer_only.rank{r}.json`` (the r1 capture takes them right after its full-prefix worker
# build, before any forward, as each pool takes its own), and layer L's cache set (ratio, SWA window / ring / pages,
# state rings and dtype, index page size, pool / backend classes) equals ``facts/sgl_dsv4.json``; a whole-model
# forward on it raises. The numerics of the same layer on the same inputs are covered by the GPU A/B
# (GPU_REVERIFY G15: one task verified with and without ``MK_SGL_LAYER_ONLY_OFF=1``, results byte-identical).

LAYER_ONLY_KEY = "layer_only_pools"
OFF_ENV = "MK_SGL_LAYER_ONLY_OFF"            # "1": every pool of the process tree builds the full prefix (A/B)
POOL_DIR_PREFIX = "mk_pool_"                # mp_harness.RankPool: tempfile.mkdtemp(prefix=f"mk_pool_{label}_")
MKDTEMP_SUFFIX = 8                          # tempfile's random suffix length
GENERATE_ENV = "MK_UT_LITE_GENERATE"        # synth_ref: "1" in a process that may generate the live reference
LAYER_ONLY_LABELS = ("native", "native_refs", "candidate", "perf_baseline")
LAYER_ONLY_PREFIXES = ("ctl_", "task_")
FULL_LABELS = ("synth_ref",)                # documented here; any label not listed above is full prefix too
DIGEST_FACTS = "sgl_fix_layer_only.rank{r}.json"     # facts/: layer L's tensor sha256s, written by the r1 capture
DIGEST_SCHEMA = "mk.sgl_fix.layer_only/1"
LAYER_ONLY_MODEL_TYPES = ("deepseek_v4",)
# config switches that make layer L depend on its neighbours at construction or in the model loop (V4.1 / bounded
# replay / engram): a layer-only build of such a model is refused
NEIGHBOUR_KEYS = ("hc_pre_from_prev_sublayer", "kv_source_layer_ids", "index_source_layer_ids", "engram_layer_ids",
                  "vision_n_layers")
NEIGHBOUR_ID_KEYS = ("candidate_source_layer_id",)   # -1 / absent = none (SGLang's configs/deepseek_v4.py default)
GEOMETRY_KEYS = ("layer_id", "compress_ratio", "swa_window", "swa_ring_size", "swa_pages", "page_size", "state_ring",
                 "state_dtype", "index_page_size", "unified_kv_fp8", "hc_fused")
WEIGHT_EXACT_KINDS = ("params", "buffers")
WEIGHT_LAZY_KINDS = ("attrs", "deep")       # may hold attributes a layer builds at its first forward
LAYER_ONLY_TAG = "[sgl_fix r1] layer-only pool"


def layer_only_requested(meta):
    """``meta.sgl_fix.layer_only_pools`` is exactly True (the opt-in; default off)."""
    b = (meta or {}).get(META_KEY)
    return isinstance(b, dict) and b.get(LAYER_ONLY_KEY) is True


def layer_only_meta_problems(meta):
    """Static problems of the opt-in key: not a bool, or set on a task that is not an SGLang DSv4 task."""
    b = (meta or {}).get(META_KEY)
    if not isinstance(b, dict) or LAYER_ONLY_KEY not in b:
        return []
    v = b[LAYER_ONLY_KEY]
    if not isinstance(v, bool):
        return [f"meta.{META_KEY}.{LAYER_ONLY_KEY} {v!r} is not a bool"]
    if v and not (isinstance((meta or {}).get("sgl_dsv4"), dict)
                  or (meta or {}).get("layer_harness") == "cases_sglang_dsv4_mt"):
        return [f"meta.{META_KEY}.{LAYER_ONLY_KEY}: layer-only pools exist for SGLang DeepSeek-V4 tasks only"]
    return []


def pool_label(argv=None):
    """The mp_harness pool label of this rank process, read off its own command line: the ``--ctl`` dir of
    ``mp_harness.py serve`` (``RankPool``: ``tempfile.mkdtemp(prefix=f"mk_pool_{label}_")``, 8 random chars). None
    when the process is not a pool rank (one-shot legs, tools, generators' helpers): such a process is never
    layer-only. No environment variable can set it (an inherited one would label every pool alike)."""
    argv = list(sys.argv if argv is None else argv)
    # PORT: the pool rank is ``mk_ut/rank_exec.py serve --task T --ctl D`` (OLD mp_harness.py serve)
    if len(argv) < 2 or os.path.basename(str(argv[0])) not in ("mp_harness.py", "rank_exec.py") \
            or argv[1] != "serve":
        return None
    ctl = None
    for i, a in enumerate(argv):
        if a == "--ctl" and i + 1 < len(argv):
            ctl = argv[i + 1]
        elif isinstance(a, str) and a.startswith("--ctl="):
            ctl = a[len("--ctl="):]
    if not ctl:
        return None
    base = os.path.basename(os.path.normpath(ctl))
    n = len(POOL_DIR_PREFIX)
    if not base.startswith(POOL_DIR_PREFIX) or len(base) <= n + MKDTEMP_SUFFIX + 1 or \
            base[-MKDTEMP_SUFFIX - 1] != "_":
        return None
    return base[n:-MKDTEMP_SUFFIX - 1]


def layer_only_label(label):
    return isinstance(label, str) and (label in LAYER_ONLY_LABELS or
                                       any(label.startswith(p) and len(label) > len(p) for p in LAYER_ONLY_PREFIXES))


def layer_only_decision(meta, dsv4, label, environ=None, generate=False):
    """(layer_only, why): layer-only only for an opted-in DSv4 task, in a pool whose label never generates, in a process
    that may not generate, on a build not asked to generate."""
    env = os.environ if environ is None else environ
    if not layer_only_requested(meta):
        return False, "not requested (meta.sgl_fix.layer_only_pools)"
    if not dsv4:
        return False, "not an SGLang DSv4 task"
    if generate or env.get(GENERATE_ENV) == "1":
        return False, "a generating process (the live reference needs the full prefix)"
    off = env.get(OFF_ENV)
    if off not in (None, "", "0", "1"):
        raise FixError(f"{OFF_ENV}={off!r}: only 1 (every pool full prefix) or 0 / unset (layer-only pools)")
    if off == "1":
        return False, f"{OFF_ENV}=1 (every pool full prefix)"
    if label is None:
        return False, "not an mp_harness pool rank (full prefix)"
    if label in FULL_LABELS:
        return False, f"pool {label!r} (the reference generator: full prefix)"
    if not layer_only_label(label):
        raise FixError(f"{LAYER_ONLY_TAG}: pool label {label!r} is neither a verdict pool ({list(LAYER_ONLY_LABELS)}, "
                       f"{list(LAYER_ONLY_PREFIXES)}*) nor the generator {list(FULL_LABELS)}: refused (a full-prefix "
                       "pool next to layer-only ones would mix the two builds in one verdict)")
    return True, f"pool {label!r}"


def layer_only_stage(ratios, index):
    """The first layer ``s`` of the layer-only stage [s, index+1): layer ``index``'s per-layer cache slots stay
    nonzero wherever the full-prefix pool's are -- its unified KV slot (``index - s``) for index >= 1, and for a c4
    layer with an earlier c4 layer its index-K slot (the c4 layers before it in the stage). ``ratios``: the vehicle's
    ``compress_ratios``."""
    i = int(index)
    if i == 0:
        return 0
    r = ratios[i] if isinstance(ratios, list) and i < len(ratios) else None
    prev = [j for j in range(i) if isinstance(ratios, list) and ratios[j] == r == 4]
    return min(i - 1, prev[-1]) if prev else i - 1


def vehicle_ratios(cfg):
    for _, d in levels(cfg):
        v = d.get("compress_ratios")
        if isinstance(v, list):
            return v
    return None


def layer_only_config_refusal(cfg):
    """Refusal text when the (merged) model config makes layer L depend on its neighbours, else None."""
    mt = None
    for _, d in levels(cfg):
        mt = mt or d.get("model_type")
    if mt not in LAYER_ONLY_MODEL_TYPES:
        return f"{LAYER_ONLY_TAG}: model_type {mt!r} is not one of {list(LAYER_ONLY_MODEL_TYPES)}: refused"
    for _, d in levels(cfg):
        for k in NEIGHBOUR_KEYS:
            v = d.get(k)
            if v not in (None, False, 0, [], {}, ""):
                return (f"{LAYER_ONLY_TAG}: config {k}={v!r} makes layer L depend on its neighbours (V4.1 / bounded "
                        "replay / engram): refused (run this task with full-prefix pools)")
        for k in NEIGHBOUR_ID_KEYS:
            v = d.get(k)
            if v not in (None, -1):
                return (f"{LAYER_ONLY_TAG}: config {k}={v!r} makes layer L depend on its neighbours: refused (run this "
                        "task with full-prefix pools)")
    return None


def layer_only_structure_problems(kinds, start, end, index, n_layers, outer=None, first=None):
    """Problems of a layer-only model's stage: ``kinds`` = one of "missing" / "real" per layer (the model's
    ``layers``), ``start`` / ``end`` = the model's ``start_layer`` / ``end_layer`` (``outer`` = the CausalLM's pair, if
    any), ``index`` = the layer under test, ``first`` = the stage's first layer (``layer_only_stage``; default
    ``index``), ``n_layers`` = the vehicle's K. A missing layer under test, a real layer outside [first, index+1), a
    stand-in inside it, another stage or a list of another length is refused."""
    out = []
    i = int(index)
    f = i if first is None else int(first)
    if len(kinds) != int(n_layers):
        out.append(f"the model holds {len(kinds)} layers, the vehicle {n_layers}")
    if (start, end) != (f, i + 1):
        out.append(f"the model's stage is [{start}, {end}), not [{f}, {i + 1})")
    if outer is not None and tuple(outer) != (start, end):
        out.append(f"the CausalLM exposes stage {list(outer)}, the model [{start}, {end})")
    if not 0 <= i < len(kinds) or kinds[i] != "real":
        out.append(f"layer {i} (under test) is {'absent' if not 0 <= i < len(kinds) else kinds[i]}, not a built layer")
    real = [j for j, k in enumerate(kinds) if k == "real" and not f <= j <= i]
    if real:
        out.append(f"layer(s) {real} built outside the stage [{f}, {i + 1})")
    gaps = [j for j in range(f, i) if j < len(kinds) and kinds[j] != "real"]
    if gaps:
        out.append(f"layer(s) {gaps} of the stage [{f}, {i + 1}) not built")
    other = [j for j, k in enumerate(kinds) if k not in ("real", "missing")]
    if other:
        out.append(f"layer(s) {other} neither a built layer nor a PPMissingLayer stand-in")
    return out


def weight_index_problems(recorded, live, lazy_none=()):
    """Layer L's tensor index in a layer-only pool (``live``, ``prefix_live_sglang.layer_payload``'s index) against the
    capture's ``layer_weights/rank{r}.json`` (``recorded``, the full-prefix pool's). Exact on the layer class and every
    parameter / buffer (name, shape, dtype, stride); for attrs / deep tensors exact on every name both hold, a name only
    the record holds allowed only when it is in ``lazy_none`` (the live layer's attribute is still None: built at the
    layer's first forward, after the record's prefix run), a name only the live index holds refused."""
    if not isinstance(recorded, dict):
        return ["layer_weights index missing (the capture's layer_weights/rank{r}.json)"]
    out = []
    if recorded.get("layer_class") != live.get("layer_class"):
        out.append(f"layer class {live.get('layer_class')!r} != recorded {recorded.get('layer_class')!r}")
    for kind in WEIGHT_EXACT_KINDS + WEIGHT_LAZY_KINDS:
        rec, liv = recorded.get(kind) or {}, live.get(kind) or {}
        for n in sorted(set(rec) | set(liv)):
            if n in rec and n in liv:
                if list(map(_jsonable, rec[n])) != list(map(_jsonable, liv[n])):
                    out.append(f"{kind} {n}: {liv[n]} != recorded {rec[n]}")
            elif n in rec:
                if kind in WEIGHT_EXACT_KINDS or n not in set(lazy_none):
                    out.append(f"{kind} {n}: recorded, not in the layer-only layer")
            else:
                out.append(f"{kind} {n}: in the layer-only layer, not recorded")
    for k in ("aliases", "tensor_attrs", "ctor_skipped"):
        if (k in live or k in recorded) and live.get(k) != recorded.get(k):
            out.append(f"{k}: {live.get(k)!r} != recorded {recorded.get(k)!r}")
    return out


def _jsonable(v):
    return list(v) if isinstance(v, tuple) else v


def layer_record(index, rank, world, layer_class, windex, digests):
    """``facts/sgl_fix_layer_only.rank{r}.json``: layer L of the capture's full-prefix build, taken right after the
    worker built the model (before any forward, as a pool takes its own): its tensor index (``layer_payload``'s) and the
    sha256 of every tensor."""
    return {"schema": DIGEST_SCHEMA, "layer": int(index), "rank": int(rank), "world": int(world),
            "layer_class": layer_class, "index": windex, "digests": digests}


def layer_record_problems(recorded, index, rank, layer_class, windex, digests):
    """A layer-only pool's layer L (``windex`` / ``digests`` before any forward) against the capture's record: the
    same layer, rank and class, the same tensor index and the same bytes in every tensor (exact, no exception)."""
    if not isinstance(recorded, dict) or recorded.get("schema") != DIGEST_SCHEMA or \
            not isinstance(recorded.get("digests"), dict) or not isinstance(recorded.get("index"), dict):
        return ["the capture's layer record (facts/" + DIGEST_FACTS + ") missing or malformed: re-capture the task "
                "with the r1 harness and meta.sgl_fix.layer_only_pools set"]
    out = []
    for k, v in (("layer", int(index)), ("rank", int(rank)), ("layer_class", layer_class)):
        if recorded.get(k) != v:
            out.append(f"record {k} {recorded.get(k)!r} != {v!r}")
    out += weight_index_problems(recorded["index"], windex)
    rec = recorded["digests"]
    for kind in sorted(set(rec) | set(digests)):
        r, l_ = rec.get(kind) or {}, digests.get(kind) or {}
        for n in sorted(set(r) | set(l_)):
            if n in r and n in l_:
                if r[n] != l_[n]:
                    out.append(f"{kind} {n}: bytes differ (sha256 {l_[n][:12]} != recorded {str(r[n])[:12]})")
            elif n in r:
                out.append(f"{kind} {n}: recorded, not in the layer-only layer")
            else:
                out.append(f"{kind} {n}: in the layer-only layer, not recorded")
    return out


def geometry_problems(recorded, live):
    """Layer L's cache geometry in a layer-only pool (``live``: the ``GEOMETRY_KEYS`` + ``source`` of
    ``prefix_live_sglang_dsv4``'s facts, measured on this pool) against the capture's ``facts/sgl_dsv4.json``."""
    if not isinstance(recorded, dict):
        return ["facts/sgl_dsv4.json missing (the capture's DSv4 cache facts)"]
    out = [f"{k}: {live.get(k)!r} != recorded {recorded.get(k)!r}" for k in GEOMETRY_KEYS
           if _jsonable(live.get(k)) != _jsonable(recorded.get(k))]
    rs, ls = recorded.get("source") or {}, live.get("source") or {}
    for k in ("pool_cls", "backend_cls"):
        if rs.get(k) != ls.get(k):
            out.append(f"source.{k}: {ls.get(k)!r} != recorded {rs.get(k)!r}")
    return out


# ---------------------------------------------------------------------------------------------------------------
# GLM-I6: the KV pool request
# ---------------------------------------------------------------------------------------------------------------

def index_topk(cfg):
    """The DSA indexer's top-k of a config (``index_topk`` at any level), else None."""
    for _, d in levels(cfg):
        v = d.get("index_topk")
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            return v
    return None


def merged_config(cfg, deployed):
    """``cfg`` with a deployed override's keys applied per level (what SGLang's model config reads for the vehicle:
    used here only to read ``index_topk`` / ``indexer_types``)."""
    out = json.loads(json.dumps(cfg if isinstance(cfg, dict) else {}))
    try:
        over = parse_override(deployed)
    except FixError:
        over = {}
    for name, lvl in [("", over)] + [(s, over[s]) for s in SUBKEYS if isinstance(over.get(s), dict)]:
        tgt = out if not name else out.setdefault(name, {})
        if isinstance(tgt, dict):
            tgt.update({k: v for k, v in lvl.items() if k not in SUBKEYS})
    return out


def dsa_owner(cfg, index):
    """(owns an index-K cache, the indexer top-k) of layer ``index``: a DSA model (``index_topk``) whose per-layer
    ``indexer_types`` (when the config has one) does not mark the layer ``shared`` (GLM-5.3: full = own indexer,
    shared = reuses an earlier layer's top-k). No ``index_topk``: (False, None). Unknown values count as owning (the
    pool request then covers the DSA runs: never short)."""
    topk = index_topk(cfg)
    if topk is None:
        return False, None
    for _, d in levels(cfg):
        v = d.get("indexer_types")
        if isinstance(v, list) and 0 <= int(index) < len(v):
            return str(v[int(index)]).lower() != "shared", topk
    return True, topk


MINIMAX_SPARSE_KEY = "sparse_attention_config"     # MiniMax-M3: per-layer sparse attention with an index-K cache


def minimax_sparse(cfg):
    """The MiniMax-M3 ``sparse_attention_config`` dict of a config (any level), else None."""
    for _, d in levels(cfg):
        v = d.get(MINIMAX_SPARSE_KEY)
        if isinstance(v, dict):
            return v
    return None


def minimax_owner(cfg, index):
    """(owns an index-K cache, the block top-k in tokens) of MiniMax-M3 layer ``index`` (dev_gv F-9): a sparse
    attention layer (``sparse_attention_freq[index] != 0``, SGLang ``get_minimax_sparse_layer_ids``) keeps a per-token
    index-K cache read by every decode step's block selection, which selects ``sparse_topk_blocks`` blocks of
    ``sparse_block_size`` tokens (so a context above their product is where the selection is not trivial). Not a
    MiniMax sparse config: (False, None). A malformed one counts as owning (the pool request is then never short)."""
    sc = minimax_sparse(cfg)
    if sc is None:
        return False, None
    tb, bs = sc.get("sparse_topk_blocks"), sc.get("sparse_block_size")
    topk = int(tb) * int(bs) if all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in (tb, bs)) \
        else None
    freq = sc.get("sparse_attention_freq")
    if isinstance(freq, list) and 0 <= int(index) < len(freq):
        return bool(freq[int(index)]), topk
    return True, topk


def index_k_owner(cfg, index):
    """(owns an index-K cache, its top-k) of layer ``index``: a DSA indexer (``dsa_owner``) or a MiniMax-M3 sparse
    attention layer (``minimax_owner``)."""
    owner, topk = dsa_owner(cfg, index)
    if topk is not None:
        return owner, topk
    return minimax_owner(cfg, index)


EAGER_PER_SIG, SEQ_STEPS, MIN_SEQ_STEPS, FRESH_STEPS = 2, 5, 4, 66   # cases_vllm / cases_sglang DecoderCases defaults
STEP_SLACK = 9                                       # cases_vllm.steps_near: a chosen step is <= ctx + 9


def _case_shape(c):
    regime = str(c.get("regime") or "decode")
    q = int(c.get("q_per_req") or 1)
    if c.get("ctx_list") is not None:
        cl = [int(x) for x in c["ctx_list"]]
    else:
        w = int(c.get("width") or 1)
        r = int(c.get("num_reqs") or (w // q if q and w % q == 0 else w))
        cl = [int(c["ctx"])] * r
    return regime, q, cl, int(c.get("steps") or 0)


def pool_need(cases, *, page, owner=False, topk=None, eager_per_sig=EAGER_PER_SIG, seq_steps=SEQ_STEPS,
              min_seq_steps=MIN_SEQ_STEPS, fresh_steps=FRESH_STEPS):
    """KV pool tokens the replay of a task's manifest cases (``ut_manifest.json`` ``layer_cases``) allocates in one
    pool process (nothing is freed): per phase group (decode, target_verify), each request row padded by ``page``
    (allocations round up to whole pages; a DSA owner's layout path also to the index page: pass page + 64):
      eager      ``eager_per_sig`` memoized steps per case:             rows at ctx_r + Q*(steps or 9 + 1)
      sequence   the main run: the group's first case with min_seq_steps captured steps, + (seq_steps - 1) * Q
      DSA runs   an index-K owner: per distinct row count T the largest case whose context exceeds the top-k
      fresh      fresh_sequence + kv_write_cases: 2 runs of ``fresh_steps`` steps, the group's first case's rows,
                 step t at t (+ Q on verify)
    An upper bound of cases_sglang / cases_sglang_mt / cases_sglang_topk's allocations (tests: GLM-I6 replay)."""
    page = max(1, int(page))
    groups = {}
    for c in cases or []:
        regime, q, cl, steps = _case_shape(c)
        groups.setdefault(regime, []).append((q, cl, max(int(steps), STEP_SLACK), int(steps)))
    need = 0
    for regime, cs_ in groups.items():
        def rows(q, cl, steps, extra):
            return sum(x + q * (steps + 1 + extra) + page for x in cl)
        need += sum(min(eager_per_sig, max(1, n)) * rows(q, cl, s, 0) for q, cl, s, n in cs_)
        # the main run: the group's first case that holds min_seq_steps consecutive captured steps (the pinned
        # _seq_run / MT per-phase run walk the sigs in manifest order); none: the largest (never short)
        first = next(((q, cl, s) for q, cl, s, n in cs_ if n >= min_seq_steps), None)
        need += rows(*first, seq_steps - 1) if first else max(rows(q, cl, s, seq_steps - 1) for q, cl, s, _ in cs_)
        if owner:
            by_t = {}
            for q, cl, s, _ in cs_:
                if topk is None or max(cl) > int(topk):
                    t = q * len(cl)
                    by_t[t] = max(by_t.get(t, 0), rows(q, cl, s, seq_steps - 1))
            need += sum(by_t.values())
        q, r = cs_[0][0], len(cs_[0][1])       # fresh_sequence / kv_write: the group's first case's rows
        need += 2 * r * sum(t + (q if regime == "target_verify" else 0) + page for t in range(1, int(fresh_steps) + 1))
    return int(need)


def manifest_cases(task_dir):
    """The ``layer_cases`` of a task's ``ut_manifest.json`` (None when it has none)."""
    man = _json(os.path.join(task_dir, "cases.json"))     # PORT(D-4): was ut_manifest.json
    cases = (man or {}).get("layer_cases")
    return cases if isinstance(cases, list) and cases else None


def pool_plan(task_dir, index, vehicle_cfg, deployed, *, page):
    """``{"need", "page", "owner", "topk"}`` of a task's pool (``pool_need`` over its manifest; the index-K ownership
    (DSA indexer or MiniMax-M3 sparse attention) from the vehicle's config with the deployed override applied), or
    None without a manifest."""
    cases = manifest_cases(task_dir)
    if cases is None or index is None:
        return None
    owner, topk = index_k_owner(merged_config(vehicle_cfg, deployed), int(index))
    pad = int(page) + (64 if owner else 0)
    return {"need": pool_need(cases, page=pad, owner=owner, topk=topk), "page": int(page), "owner": owner,
            "topk": topk}


# ---------------------------------------------------------------------------------------------------------------
# PORT(MKFIX7): GLM-I6 / GLM-I8 pool plan from the task's own plan. Inserted (the proven bytes above stay as they
# were, tests/test_vendor_hooks.py MKFIX7_EDITED): ``pool_need`` and ``pool_plan`` below re-bind the two names, so
# fw_sglang_r1's ``R.pool_plan`` (GLM-I6 request, GLM-I8 post-build check) and every caller get these; the r1
# originals stay reachable as ``_pool_need_r1`` / ``_pool_plan_r1`` (tests compare against them).
# ---------------------------------------------------------------------------------------------------------------

_pool_need_r1, _pool_plan_r1 = pool_need, pool_plan     # PORT(MKFIX7): the r1 originals (eager 2, None w/o a manifest)
# PORT(MKFIX7): the LA probe leg (kernel_workflow/layer_author/judge/CONSTANTS.json PROBE_STEPS) builds its cached /
# fresh sequences in a harness process of the task too (probe_seq._build_sglang / _build_sglang_verify)
PROBE_STEPS = 4
# PORT(MKFIX7): what a SPEC that omits a count runs (cases_vllm.DecoderCases.__init__ defaults; fresh: None ->
# cases_sglang.DecoderCases.FRESH_STEPS); tests/test_sgl_pool_plan.py reads them from the code
HARNESS_DEFAULTS = {"eager_per_sig": EAGER_PER_SIG, "seq_steps": SEQ_STEPS, "min_seq_steps": MIN_SEQ_STEPS,
                    "fresh_steps": FRESH_STEPS}
SPEC_COUNTS = ("eager_per_sig", "seq_steps", "min_seq_steps", "fresh_steps")
SPEC_READ_METHODS = ("get", "keys", "items", "values", "copy")   # SPEC.<m>(...) reads that cannot change it


def _pos_int(v):
    # PORT(MKFIX7): a plan count (an int >= 1, not a bool), else None
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 1 else None


def _plan_case(c):
    """PORT(MKFIX7): ``(regime, Q, ctx_list, steps per seed, recorded steps)`` of one manifest case, FixError when the
    case does not say what it records (fail closed: the pool is never sized from a guessed case)."""
    if not isinstance(c, dict):
        raise FixError(f"cases_sglang_r1: pool plan: a manifest case is not a dict ({c!r}): the KV pool cannot be sized")
    try:
        regime, q, cl, steps = _case_shape(c)
    except (KeyError, TypeError, ValueError) as exc:
        raise FixError(f"cases_sglang_r1: pool plan: case {c.get('sig')} has no readable shape ({exc!r}): the KV pool "
                       "cannot be sized from it")
    seeds = c.get("seeds")
    if regime not in ("decode", "target_verify") or q < 1 or not cl or min(cl) < 1 or steps < 1 or \
            not isinstance(seeds, list) or not seeds:
        raise FixError(f"cases_sglang_r1: pool plan: case {c.get('sig')} (regime {regime!r}, Q {q}, contexts {cl}, steps "
                       f"{steps}, seeds {seeds!r}) records no step the harness could replay: the KV pool cannot be "
                       "sized from it")
    return regime, q, cl, steps, steps * len(seeds)


def pool_need(cases, *, page, owner=False, topk=None, eager_per_sig=EAGER_PER_SIG, seq_steps=SEQ_STEPS,
              min_seq_steps=MIN_SEQ_STEPS, fresh_steps=FRESH_STEPS, probe_steps=PROBE_STEPS):
    """PORT(MKFIX7) (re-binds r1's ``pool_need``, kept as ``_pool_need_r1``): KV pool tokens one pool process of the
    task allocates (nothing is freed), per phase group (decode, target_verify), each request row padded by ``page``
    (allocations round up to whole pages; a DSA owner's layout path also to the index page: pass page + 64), row
    bound ``rows(case, extra) = sum_r ctx_r + Q*(max(steps, 9) + 1 + extra) + page``:
      eager      min(eager_per_sig, recorded steps = steps x seeds) memoized steps per case (the option-1 layout
                 judges every recorded step: eager_per_sig 4)
      UT legs    the main run = the group's largest case (any case the walk can pick) + (seq_steps - 1) * Q; DSA runs
                 (an index-K owner: per distinct row count T the largest case whose context exceeds the top-k);
                 fresh_sequence + kv_write_cases: 2 runs of ``fresh_steps`` steps, the group's first case's rows
      probe      the LA probe process instead of the UT legs: per group a cached and a fresh run of ``probe_steps``
      stage      ``dummy_kv`` / ``phase_kv`` batches: R requests of 1 + Q per distinct case shape
    need = max(eager + stage + max(UT legs, probe), the capture's largest single case). ``min_seq_steps`` is accepted
    (the walk's threshold) but cannot raise the bound: the main run is already the largest case. FixError on a case
    it cannot read or no case."""
    page = max(1, int(page))
    groups = {}
    for c in cases or []:
        regime, q, cl, steps, recorded = _plan_case(c)
        groups.setdefault(regime, []).append((q, cl, max(int(steps), STEP_SLACK), int(recorded)))
    if not groups:
        raise FixError("cases_sglang_r1: pool plan: the manifest has no case: the KV pool cannot be sized")
    eager = ut = probe = stage = gen = 0
    for regime, cs_ in groups.items():
        def rows(q, cl, steps, extra):
            return sum(x + q * (steps + 1 + extra) + page for x in cl)
        eager += sum(min(int(eager_per_sig), max(1, n)) * rows(q, cl, s, 0) for q, cl, s, n in cs_)
        ut += max(rows(q, cl, s, int(seq_steps) - 1) for q, cl, s, _ in cs_)
        if owner:
            by_t = {}
            for q, cl, s, _ in cs_:
                if topk is None or max(cl) > int(topk):
                    t = q * len(cl)
                    by_t[t] = max(by_t.get(t, 0), rows(q, cl, s, int(seq_steps) - 1))
            ut += sum(by_t.values())
        q, r = cs_[0][0], len(cs_[0][1])       # fresh_sequence / kv_write: the group's first case's rows
        ut += 2 * r * sum(t + (q if regime == "target_verify" else 0) + page for t in range(1, int(fresh_steps) + 1))
        probe += 2 * max(rows(q, cl, s, int(probe_steps) - 1) for q, cl, s, _ in cs_)
        stage += sum(len(cl) * (1 + q + page) for q, cl in {(q, tuple(cl)) for q, cl, _, _ in cs_})
        gen = max([gen] + [rows(q, cl, s, 0) for q, cl, s, _ in cs_])
    return int(max(eager + stage + max(ut, probe), gen))


def _spec_of(task_dir):
    """PORT(MKFIX7): the counts (``SPEC_COUNTS``) of the module-level ``SPEC = {...}`` of ``<task>/layer_hooks.py``,
    the DecoderCases arguments the harness runs; {} without a file or without a SPEC (the harness runs the defaults).
    FixError (fail closed) unless SPEC is exactly one module-level literal dict whose keys are string literals and
    whose counts are literals of the right kind, and every later use of the name only reads it (``f(**SPEC)``,
    ``SPEC[k]``, ``SPEC.get / keys / items / values / copy(...)``): an update / item assignment / ``|=`` / del /
    rebinding / ``global SPEC`` / an alias or a hand-off to other code is refused (the harness may not run the literal).
    Out of reach of the AST (documented): ``globals()`` / ``exec`` / module attribute writes from other modules."""
    import ast
    path = os.path.join(task_dir, "layer_hooks.py")
    try:
        with open(path) as fh:
            tree = ast.parse(fh.read())
    except OSError:
        return {}
    except SyntaxError as exc:
        raise FixError(f"cases_sglang_r1: pool plan: {path} does not parse ({exc}): its SPEC cannot be read")

    def refuse(node, why):
        raise FixError(f"cases_sglang_r1: pool plan: {path}:{getattr(node, 'lineno', '?')}: SPEC {why}: the steps the "
                       "harness runs cannot be read from it (one module-level literal dict, only read afterwards)")
    parent = {}
    for n in ast.walk(tree):
        for ch in ast.iter_child_nodes(n):
            parent[ch] = n
    binds = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.Global, ast.Nonlocal)) and "SPEC" in n.names:
            refuse(n, "is declared global / nonlocal (re-bindable)")
        if not (isinstance(n, ast.Name) and n.id == "SPEC"):
            continue
        p = parent.get(n)
        if isinstance(n.ctx, ast.Store):
            if p in tree.body and ((isinstance(p, ast.Assign) and len(p.targets) == 1 and p.targets[0] is n) or
                                   (isinstance(p, ast.AnnAssign) and p.target is n and p.value is not None)):
                binds.append(p)
                continue
            refuse(n, "is bound other than by a module-level ``SPEC = {...}``")
        if isinstance(n.ctx, ast.Del):
            refuse(n, "is deleted")
        if isinstance(p, ast.keyword) and p.arg is None:
            continue                                              # f(..., **SPEC)
        if isinstance(p, ast.Subscript) and p.value is n and isinstance(p.ctx, ast.Load):
            continue                                              # SPEC[k]
        if isinstance(p, ast.Attribute) and p.value is n and p.attr in SPEC_READ_METHODS and \
                isinstance(parent.get(p), ast.Call) and parent[p].func is p:
            continue                                              # SPEC.get(...)
        refuse(n, f"is used in a way that may change it or hand it on ({type(p).__name__})")
    if not binds:
        return {}
    if len(binds) > 1:
        refuse(binds[1], f"is assigned {len(binds)} times")
    d = binds[0].value
    if not isinstance(d, ast.Dict):
        refuse(d, "is not a literal dict")
    out = {}
    for k, v in zip(d.keys, d.values):
        if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
            refuse(d, "has a key that is not a string literal (a ** splat or a computed key)")
        if k.value not in SPEC_COUNTS:
            continue
        try:
            val = ast.literal_eval(v)
        except ValueError:
            refuse(v, f"[{k.value!r}] is not a literal")
        ok = (val is None or (isinstance(val, int) and not isinstance(val, bool) and val >= 0)) \
            if k.value == "fresh_steps" else _pos_int(val) is not None
        if not ok:
            refuse(v, f"[{k.value!r}] = {val!r} is not a count the harness runs")
        out[k.value] = val
    return out


def manifest_plan(task_dir):
    """PORT(MKFIX7): what the task's harness runs, from its own plan: ``{"cases", "eager_per_sig", "seq_steps",
    "min_seq_steps", "fresh_steps"}``, each count = max(cases.json, layer_hooks.py SPEC, the DecoderCases default
    ``HARNESS_DEFAULTS``): never below what the harness runs whether SPEC sets the count or not. cases.json
    ``layer_cases`` / ``eager_per_sig`` / ``sequence.steps`` / ``sequence.min_steps`` are required: a manifest
    without them (written before tools/write_cases.py stamped them) is refused (FixError, fail closed), as is an
    unreadable SPEC (``_spec_of``) or case (``_plan_case``)."""
    path = os.path.join(task_dir, "cases.json")
    man = _json(path)
    if not isinstance(man, dict):
        raise FixError(f"cases_sglang_r1: pool plan: no readable {path}: the KV pool cannot be sized from the task's plan")
    cases = man.get("layer_cases")
    if not isinstance(cases, list) or not cases:
        raise FixError(f"cases_sglang_r1: pool plan: {path} has no layer_cases: the KV pool cannot be sized")
    seq = man.get("sequence")
    got = {"eager_per_sig": _pos_int(man.get("eager_per_sig")),
           "seq_steps": _pos_int(seq.get("steps")) if isinstance(seq, dict) else None,
           "min_seq_steps": _pos_int(seq.get("min_steps")) if isinstance(seq, dict) else None}
    bad = sorted(k for k, v in got.items() if v is None)
    if bad:
        raise FixError(f"cases_sglang_r1: pool plan: {path} gives no count for {bad} (eager_per_sig, sequence.steps, "
                       "sequence.min_steps: written by tools/write_cases.py): the KV pool cannot be sized from the plan")
    spec = _spec_of(task_dir)
    for k in ("eager_per_sig", "seq_steps", "min_seq_steps"):
        got[k] = max(got[k], HARNESS_DEFAULTS[k], spec.get(k) or 0)
    got["fresh_steps"] = max(HARNESS_DEFAULTS["fresh_steps"], spec.get("fresh_steps") or 0)
    for c in cases:
        _plan_case(c)
    return dict(got, cases=cases)


def pool_plan(task_dir, index, vehicle_cfg, deployed, *, page):
    """PORT(MKFIX7) (re-binds r1's ``pool_plan``, kept as ``_pool_plan_r1``): ``{"need", "page", "owner", "topk",
    "eager_per_sig", "seq_steps", "min_seq_steps", "fresh_steps"}`` of a task's pool: ``pool_need`` over the task's
    plan (``manifest_plan``), the index-K ownership (DSA indexer or MiniMax-M3 sparse attention) from the vehicle's
    config with the deployed override applied. Never None: a task without a readable plan or layer index is refused
    (FixError), never sized by a default."""
    plan = manifest_plan(task_dir)
    if index is None:
        raise FixError("cases_sglang_r1: pool plan: no layer index (meta.representative_index): the index-K ownership "
                       "and so the KV pool's need cannot be derived")
    owner, topk = index_k_owner(merged_config(vehicle_cfg, deployed), int(index))
    pad = int(page) + (64 if owner else 0)
    need = pool_need(plan["cases"], page=pad, owner=owner, topk=topk, eager_per_sig=plan["eager_per_sig"],
                     seq_steps=plan["seq_steps"], min_seq_steps=plan["min_seq_steps"], fresh_steps=plan["fresh_steps"])
    return {"need": need, "page": int(page), "owner": owner, "topk": topk,
            **{k: plan[k] for k in ("eager_per_sig", "seq_steps", "min_seq_steps", "fresh_steps")}}
# ---- end PORT(MKFIX7) ------------------------------------------------------------------------------------------


REQUEST_PAGE = 64    # the page the request assumes before the worker exists (SGLang's DSA page; others are smaller)


OOM_TEXT = ("out of memory (SGLang KV pool capacity): the worker's KV pool holds {cap} tokens, below the {need} "
            "the cases need (requested {req}): SGLang sized it to the GPU memory free at its profile "
            "(min(profiled, max_total_tokens)) -- other pools were loading; retry with fewer pools alive")


def capacity_problem(cap, need, requested):
    """The out-of-memory text when a pool of ``cap`` free tokens cannot hold the ``need`` of its cases, else None."""
    if int(cap) < int(need):
        return OOM_TEXT.format(cap=int(cap), need=int(need), req=int(requested))
    return None


# ---------------------------------------------------------------------------------------------------------------
# GLM-I4: the returned top-k reference check with target_verify steps
# ---------------------------------------------------------------------------------------------------------------

def _topk_out(task_dir=None):
    return _sibling("topk_out", task_dir)


def verify_rows_of(step):
    """(rows, per-row limits, problems) of a step's returned top-k: a decode step -> (number of sequences, their
    seq_lens, []) exactly as ``topk_out.reference_problems``; a target_verify step (``extra.verify``) -> (R x Q, the
    row lengths P_r + j + 1 in request-major order, problems of the record itself)."""
    T = _topk_out()
    sl = T._seq_lens_of(step)
    v = (step.get("extra") or {}).get("verify")
    if not isinstance(v, dict):
        return (len(sl) if sl else None), sl, []
    q, pre = v.get("q_per_req"), v.get("prefix_lens")
    if isinstance(q, bool) or not isinstance(q, int) or q < 1 or not isinstance(pre, list) or not pre:
        return None, None, ["extra.verify without an integer q_per_req >= 1 and prefix_lens"]
    pre = [int(p) for p in pre]
    probs = []
    if not sl:
        probs.append("verify step without kv_window")
    elif sl != [p + q for p in pre]:
        probs.append(f"kv_window seq_lens {sl} != prefix_lens + Q {[p + q for p in pre]}")
    return len(pre) * q, [p + j + 1 for p in pre for j in range(q)], probs


def topk_reference_problems(ref, decl):
    """``topk_out.reference_problems`` with target_verify steps: a verify step holds R x Q token rows (request-major),
    row r*Q + j bounded by its own length P_r + j + 1 (a position of a later draft token of the same request is
    refused -- stricter than the per-sequence P_r + Q); the kv_window is cross-checked against ``extra.verify``.
    Decode steps: exactly the pinned rule (same texts)."""
    import torch
    T = _topk_out()
    steps = (ref or {}).get("steps") or []
    if not any(isinstance((s.get("extra") or {}).get("verify"), dict) for s in steps):
        return T.reference_problems(ref, decl)
    out = []
    try:
        kind = T.ref_kind(steps)
    except RuntimeError as exc:
        return [str(exc)]
    if bool(decl) != (kind == "own"):
        return [f"the reference's steps return top-k kind {kind!r} but meta.compare.topk_out is "
                f"{'set' if decl else 'absent'}"]
    if not decl:
        return out
    width = int(decl.get("width") or 0)
    for i, s in enumerate(steps):
        rec = (s.get("extra") or {}).get("topk_out") or {}
        p = rec.get("positions")
        if not T.is_index(p) or p.dim() != 2:
            out.append(f"step {i}: topk_out.positions is not an integer [rows, k] tensor")
            continue
        verify = isinstance((s.get("extra") or {}).get("verify"), dict)
        n, lim, probs = verify_rows_of(s)
        out += [f"step {i}: {m}" for m in probs]
        if n is not None and int(p.shape[0]) != n:
            what = (f"{n} token rows (R x Q)" if verify else f"{n} sequences")
            out.append(f"step {i}: topk_out has {int(p.shape[0])} rows, the step {what}")
        if width and int(p.shape[1]) != width:
            out.append(f"step {i}: topk_out width {int(p.shape[1])} != declared {width}")
        t = p.to(torch.int64)
        if lim and int(p.shape[0]) == len(lim):
            bound = torch.tensor(lim, dtype=torch.int64).unsqueeze(-1)
            bad = (t != -1) & ((t < 0) | (t >= bound))
            if bool(bad.any()):
                row = int(bad.any(-1).nonzero()[0, 0])
                out.append(f"step {i}: topk_out holds a position outside [0, seq_len) other than -1"
                           + (f" (row {row}: limit {lim[row]})" if verify else ""))
        if not torch.equal(T.canonical_rows(t), t):
            out.append(f"step {i}: topk_out rows are not canonical ({T.RULE})")
        if not bool(T.rows_set_like(t).all()):
            out.append(f"step {i}: topk_out rows are not set-like (a repeated position)")
        nv = rec.get("n_valid")
        if verify and nv is not None and [int(x) for x in nv] != (t >= 0).sum(-1).tolist():
            out.append(f"step {i}: topk_out.n_valid disagrees with its positions")
        if len(out) >= 8:
            break
    return out


def topk_facts_of_refs(refs, decl):
    """``topk_out.facts_of_refs`` whose per-rank problems are ``topk_reference_problems``."""
    T = _topk_out()
    f = T.facts_of_refs(refs, decl)
    live = [r for r in refs or [] if r is not None]
    f["problems"] = {str(r): topk_reference_problems(ref, decl) for r, ref in enumerate(live)}
    return f


# ---------------------------------------------------------------------------------------------------------------
# the installer
# ---------------------------------------------------------------------------------------------------------------

class _State:
    """Per-process facts of the installed task (one task per pool process)."""

    def __init__(self, task_dir, meta):
        self.task = task_dir
        self.meta = meta or {}
        self.engine = dict(((self.meta.get("regime") or {}).get("engine")) or {})
        self.index = self.meta.get("representative_index")
        src = None
        if self.meta.get("model_path"):
            src = _json(os.path.join(os.path.abspath(self.meta["model_path"]), "config.json"))
        self.src_cfg = src
        self.dsv4 = isinstance(self.meta.get("sgl_dsv4"), dict) or \
            self.meta.get("layer_harness") == "cases_sglang_dsv4_mt"
        self.generate = False             # the DSv4 build in progress was asked to generate (DS-I6: never layer-only)
        self.pool_label = None            # this rank's mp_harness pool label (pool_label), set at the worker build
        self.layer_only = None            # the layer-only record of this pool (DS-I6), None = full prefix
        self.cs = self.pls = self.cv = None


def _check_sha(mod, name):
    f = getattr(mod, "__file__", None)
    if not f or _sha(f) not in KNOWN_SHA[name]:
        raise FixError(f"{GEN}: {f} is not a {name} this generation can patch (bytes unknown): re-vendor the harness")


def _harness_cs(cv):
    """The ``cases_sglang`` module object a harness module ``cv`` sits on (``cv`` itself on the plain path)."""
    cs = getattr(cv, "cs", None)
    if cs is not None and hasattr(cs, "LayerEnv") and hasattr(cs, "truncated_config"):
        return cs
    if hasattr(cv, "LayerEnv") and hasattr(cv, "truncated_config"):
        return cv
    raise FixError(f"{GEN}: {getattr(cv, '__file__', cv)} is not an SGLang harness module")


class _Self:
    """This module's namespace as an object (``install`` hands it to the patch modules): its globals, whether or not
    the loader registered the module in ``sys.modules``."""

    def __getattr__(self, name):
        try:
            return globals()[name]
        except KeyError:
            raise AttributeError(name) from None


def install(task_dir, cv):
    """Patch the task's loaded SGLang harness (``cv``: the module its cases.py loaded) with this generation's
    repairs; idempotent per module object. Refuses (FixError) when the task does not declare the generation, this is
    not the task's own copy of the registry, a pinned module's bytes are unknown, or the modules were already
    installed for another task."""
    task_dir = os.path.abspath(task_dir)
    meta = _json(os.path.join(task_dir, "meta.json"), {}) or {}
    if not declared(meta):
        raise FixError(f"{GEN}: {task_dir}/meta.json does not declare meta.{META_KEY} generation {GEN!r}")
    own = os.path.join(task_dir, "cases_sglang_r1.py")
    if os.path.isfile(own) and os.path.realpath(own) != os.path.realpath(__file__):
        raise FixError(f"{GEN}: install from {__file__}, but the task holds its own {own}: load the task's copy")
    cs = _harness_cs(cv)
    fs = cs._fs
    pls = cs._load_near(task_dir, "prefix_live_sglang")
    mods = [(cs, "cases_sglang.py"), (fs, "fw_sglang.py"), (pls, "prefix_live_sglang.py"),
            (cs.lcs, "layer_capture_sglang.py")]
    if cv is not cs:
        mods.append((cv, os.path.basename(getattr(cv, "__file__", "") or "")))
    for mod, name in mods:
        if name not in KNOWN_SHA:
            raise FixError(f"{GEN}: {getattr(mod, '__file__', mod)} is not a harness module this generation patches")
        _check_sha(mod, name)
    for mod, _ in mods:
        prev = getattr(mod, TASK_MARK, None)
        if prev is not None and prev != os.path.realpath(task_dir):
            raise FixError(f"{GEN}: {getattr(mod, '__file__', mod)} was installed for {prev}, not {task_dir}: one "
                           "task per process")
    st = _State(task_dir, meta)
    st.cs, st.pls, st.cv = cs, pls, cv
    R = _Self()
    F = _sibling("fw_sglang_r1", task_dir)
    P = _sibling("prefix_live_sglang_r1", task_dir)
    F.patch_fw(fs, st, R)
    F.patch_cases(cs, st, R)
    P.patch_prefix(pls, st, R)
    F.patch_top(cv, st, R)
    if hasattr(cv, "Dsv4EnvMixin"):
        F.patch_dsv4_build(cv, st, R)
    for mod, _ in mods:
        setattr(mod, TASK_MARK, os.path.realpath(task_dir))
    return st
