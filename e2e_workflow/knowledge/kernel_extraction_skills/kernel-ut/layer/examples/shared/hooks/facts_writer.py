# ported from: kernel_workflow/layer/scripts/facts.py @044c6464; changes: the contract_draft readings it imported (_capture_summary_read, _sglang_capture + helpers, verbatim @044c6464) appended; ut_manifest.json -> cases.json; topk_out.py optional (vLLM hooks/ have none); SGLang DSA index-K cache record (MKUT8 T07); write_capture_facts (the capture's facts writer, called from the shims' setup in generation mode; prefix_topk.json, state_layout, the harness kv_format record MKUT8 T03); generate_facts (act_stats pools / topk_out.json after generate, MKUT8 T03 / T07). Every change is PORT-marked. Method (layer/examples), never pinned in the judge.
"""Deployment facts of a layer task, as json only (UT-lite, docs/ut_lite_design.md §6).

A UT-lite task keeps no tensor file. What its consumers need besides tensors
-- the reference's KV geometry, the IR op priorities, the first step's call arguments, the index-set
declaration, the activation scales a seeded input is drawn at -- lives in ``<task>/facts/*.json``:

  capture_summary.json  exactly ``contract_draft._capture_summary_read`` of the rank-0 live reference (IR priorities,
                        per-cache summary + geometry, the first step's boundary / layer call descriptions, the
                        legacy flat KV keys): what contract_draft reads; an SGLang DeepSeek-V4 task (meta.sgl_dsv4)
                        adds ``hc_calls`` (``hc_calls_summary``: its recorded hc_pre / hc_post calls)
  weight_strides.json   (optional) weight strides for a weight index that predates strides
  sglang_capture.json   SGLang only: ``contract_draft._sglang_capture`` restricted to its json fields
  layer.json            the recorder's identity: layer, layer_index, boundaries (order), call_names, the first step's
                        arg / kwarg / out descriptions and arg roles (positions / ids / act / none)
  framework.json        the recording process's ``framework`` record (ir_op_priority, ir_torch_wrap; SGLang layer_flags)
  kv.json               per KV cache the replay geometry (key, path, legacy, block_size, kv_block_dim, window,
                        tokens_per_entry, entries_per_block, page_shape, page_dtype, value_format, spec) and the
                        decoded page value profile (mean, RMS per page element) the seeded fill is drawn at
  index_sets.json       ``layer_capture.index_set_declaration`` of the reference
  act_stats.json        per layer arg: role, replication across ranks, mean and RMS per element of a token's row (all dims but dim 0) per rank group;
                        per ctx bucket: rms / amax of every layer arg / output and every boundary call's output;
                        resample pools of ``meta.io`` carried args (a few small rows)
  steps.json            the recorded step structure: per step seq_lens, width, bucket, boundary call counts
                        (an MT task, meta.mt: + per step case / phase / num_reqs / q_per_req / tokens from the
                        reference's mk_cases index, bucket of the longest request, top-level bucket_rule)
  workload.json         contexts, widths, steps per (ctx, width) run, observed weighting if any (an MT task: each run
                        also names its case sig / phase / num_reqs / q_per_req, + the task's phases)
  topk_out.json         (U3) a layer that returns its own top-k: ``topk_out.facts_of_refs`` -- the declaration
                        (meta.compare.topk_out), per step shape / valid counts, every rank's reference problems
  verify.json           (MT, only a task whose meta.mt.phases holds target_verify; required there) the speculative
                        verify batch the worker built (``fw_sglang_verify.verify_facts``, written by the capture slot's
                        rank-0 worker, completed and checked by the freeze: ``verify_body`` / ``verify_problems``):
                        algorithm, spec input class, Q, topk 1, static ragged mode, seq_lens semantics, num_reqs /
                        widths of the verify grid, source (serve flags, meta.mt.verify)
  weight_stats.json     (``facts.py weights``; ``weights_source: seeded``) per rank, every loaded weight tensor:
                        its values (small), per-slice mean / std (float) or value histogram (bytes, codes, ids)

Subcommands::

  facts.py check <task|facts dir>          the facts a lite task needs are present and well formed
  facts.py show <task> [name]              print one facts file

Nothing here pins anything; ``task_scaffold pin`` hashes ``facts/`` as a directory for a lite task.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = "mk.facts/1"
FACT_FILES = ("capture_summary", "layer", "framework", "kv", "index_sets", "act_stats", "steps", "workload")
OPTIONAL_FILES = ("weight_strides", "sglang_capture", "weight_stats", "topk_out", "verify")
ROLES = ("positions", "ids", "act", "none", "other")
SIG_DIGITS = 6


# ---------------------------------------------------------------------------------------------------------
# json helpers (no torch)
# ---------------------------------------------------------------------------------------------------------

def _topk_out():
    import importlib.util
    m = sys.modules.get("_facts_topk_out")
    if m is None and not os.path.isfile(os.path.join(HERE, "topk_out.py")):   # PORT: vLLM hooks/ hold no topk_out.py
        return None
    if m is None:
        spec = importlib.util.spec_from_file_location("_facts_topk_out", os.path.join(HERE, "topk_out.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules["_facts_topk_out"] = m
        spec.loader.exec_module(m)
    return m


# SGLang harness fix generation r1 (cross_sgl A4, GLM-I4): an r1 task's facts/topk_out.json is written by the r1
# registry's ``topk_facts_of_refs`` (target_verify steps hold R x Q token rows); every other task: topk_out's own
R1_REGISTRY = "cases_sglang_r1.py"
R1_META_KEY = "sgl_fix"
R1_FILES = ("cases_sglang_r1.py", "fw_sglang_r1.py", "prefix_live_sglang_r1.py")


def _r1_facts(meta, task):
    """The r1 registry of an r1 task (``meta.sgl_fix`` declared, or the task holds an r1 file): the task's vendored
    ``cases_sglang_r1.py`` (its pinned copy), else this dir's; None for every other task (never loaded).
    RuntimeError for an r1 task when neither exists (never written as a pre-r1 task)."""
    held = bool(task) and any(os.path.isfile(os.path.join(task, f)) for f in R1_FILES)
    if R1_META_KEY not in (meta or {}) and not held:
        return None
    path = os.path.join(task, R1_REGISTRY) if task and os.path.isfile(os.path.join(task, R1_REGISTRY)) \
        else os.path.join(HERE, R1_REGISTRY)
    if not os.path.isfile(path):
        raise RuntimeError(f"{task}: an sgl_fix r1 task (meta.{R1_META_KEY} / its files) but no {R1_REGISTRY} in "
                           "the task or next to facts.py: its top-k facts cannot be written")
    import importlib.util
    path = os.path.realpath(path)
    key = "_facts_sgl_r1_" + hashlib.sha256(path.encode()).hexdigest()[:12]
    m = sys.modules.get(key)
    if m is None:
        spec = importlib.util.spec_from_file_location(key, path)
        m = importlib.util.module_from_spec(spec)
        sys.modules[key] = m
        try:
            spec.loader.exec_module(m)
        except BaseException:
            sys.modules.pop(key, None)
            raise
    return m


MT_MODULE = "_mk_mt_cases"      # ut_manifest.MT_MODULE: scripts/mt_cases.py loaded by path under one name
MT_BUCKET_RULE = ("MT task (meta.mt): a step's bucket is nearest_bucket(max(seq_lens)) -- the longest request, the "
                  "case's bucket label C = max(ctx_list) of its sig; width = len(seq_lens) (requests R); tokens = R x "
                  "q_per_req (T rows); case / phase / num_reqs / q_per_req from the reference's mk_cases index. "
                  "Every other task: nearest_bucket(seq_lens[0]), no such keys")
# An SGLang DeepSeek-V4 task (``is_sgl_dsv4_meta``; opt-in, every other MT task keeps MT_BUCKET_RULE byte for byte):
# a target_verify step records the framework's seq_lens = P (the prefix, before the backend adds the step's Q rows,
# verify.json seq_lens_semantics prefix_excl_q), not a decode step's history + 1, so nearest_bucket(max(P)) put a
# case's first verify step (P = C) one bucket below its label C. Such a step holds P tokens of history like a decode
# step at seq_len P + 1: bucket = nearest_bucket(max(seq_lens) + 1).
SGL_DSV4_MT_BUCKET_RULE = ("MT task (meta.mt), SGLang DeepSeek-V4 harness: a decode step's bucket is "
                           "nearest_bucket(max(seq_lens)); a target_verify step's (seq_lens = the prefix P, Q "
                           "excluded) is nearest_bucket(max(seq_lens) + 1) -- P tokens of history, as a decode step at "
                           "seq_len P + 1; either way the case's bucket label C = max(ctx_list) of its sig; width = "
                           "len(seq_lens) (requests R); tokens = R x q_per_req (T rows); case / phase / num_reqs / "
                           "q_per_req from the reference's mk_cases index")


def _mt():
    """scripts/mt_cases.py (multi-batch / verify case model), by path."""
    import importlib.util
    m = sys.modules.get(MT_MODULE)
    if m is None:
        spec = importlib.util.spec_from_file_location(MT_MODULE, os.path.join(HERE, "mt_cases.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[MT_MODULE] = m
        try:
            spec.loader.exec_module(m)
        except BaseException:
            sys.modules.pop(MT_MODULE, None)
            raise
    return m


SGL_DSV4_MODULE = "_mk_sgl_dsv4"
SGL_DSV4_HARNESS = "cases_sglang_dsv4_mt"     # sgl_dsv4.HARNESS / META_KEY (a test pins them): no load for others
SGL_DSV4_META_KEY = "sgl_dsv4"
HC_CALLS_KEY = "hc_calls"                     # capture_summary.json key (DSv4-SGLang only), see hc_calls_summary


def _sgl_dsv4():
    """scripts/sgl_dsv4.py (the SGLang DeepSeek-V4 harness registry), by path."""
    import importlib.util
    m = sys.modules.get(SGL_DSV4_MODULE)
    if m is None:
        spec = importlib.util.spec_from_file_location(SGL_DSV4_MODULE, os.path.join(HERE, "sgl_dsv4.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[SGL_DSV4_MODULE] = m
        try:
            spec.loader.exec_module(m)
        except BaseException:
            sys.modules.pop(SGL_DSV4_MODULE, None)
            raise
    return m


def is_sgl_dsv4_meta(meta):
    """Whether the meta declares the SGLang DeepSeek-V4 harness (``sgl_dsv4.declared``); sgl_dsv4 is not loaded for a
    meta that neither names its harness nor carries ``meta.sgl_dsv4`` (every other task)."""
    m = meta or {}
    if not (m.get("layer_harness") == SGL_DSV4_HARNESS or SGL_DSV4_META_KEY in m):
        return False
    return bool(_sgl_dsv4().declared(m))


def hc_calls_summary(ref):
    """The mHC boundary calls (``hc_pre`` / ``hc_post``) a DSv4-SGLang live reference recorded, as json: the
    payload's ``hc_calls`` declaration (``names``, ``steps``: how many recorded steps carry them), the steps that
    carry them, the number of calls of each name per such step, and the first such step's calls described
    (``which`` / ``norm`` as recorded; args / out as {shape, dtype}). These records live under the step key
    ``hc_calls`` (never in ``boundaries``: fold_bases / StreamTap must not see them). None when the reference carries
    none."""
    decl = (ref or {}).get(HC_CALLS_KEY)
    steps = [(i, s.get(HC_CALLS_KEY)) for i, s in enumerate((ref or {}).get("steps") or [])
             if isinstance(s, dict) and isinstance(s.get(HC_CALLS_KEY), dict) and s.get(HC_CALLS_KEY)]
    if not steps and not isinstance(decl, dict):
        return None

    def calls(v):
        return list(v) if isinstance(v, (list, tuple)) else ([v] if isinstance(v, dict) else [])

    decl = decl if isinstance(decl, dict) else {}
    names = [str(n) for n in decl.get("names") or []] or sorted({str(n) for _, h in steps for n in h})
    counts = {n: sorted({len(calls(h.get(n))) for _, h in steps}) for n in names}
    first = steps[0][1] if steps else {}
    desc = {}
    for n in names:
        out = []
        for c in calls(first.get(n)):
            out.append({k: (_desc(v) if k in ("args", "kwargs", "out") else
                            (v if v is None or isinstance(v, (bool, int, float, str)) else type(v).__name__))
                        for k, v in c.items()})
        desc[n] = out
    return {"names": names, "declared_steps": decl.get("steps"), "steps": [i for i, _ in steps],
            "calls_per_step": {n: (c[0] if len(c) == 1 else c) for n, c in counts.items()}, "first_step": desc}


def is_mt_meta(meta):
    """Whether the meta declares MT cases (``meta.mt``): only then do the step / workload facts carry MT keys."""
    return (meta or {}).get("mt") is not None and _mt().mt_of(meta) is not None


def facts_dir(task):
    return os.path.join(os.path.abspath(task), "facts")


def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=False)
        fh.write("\n")
    os.replace(tmp, path)


def read(task, name, default=None):
    """``<task>/facts/<name>.json`` (or a facts dir given directly), ``default`` when absent."""
    d = task if os.path.basename(os.path.normpath(task)) == "facts" else facts_dir(task)
    return _json(os.path.join(d, f"{name}.json"), default)


def has(task, name):
    d = task if os.path.basename(os.path.normpath(task)) == "facts" else facts_dir(task)
    return os.path.isfile(os.path.join(d, f"{name}.json"))


def _r(x):
    """A float rounded to SIG_DIGITS significant digits (json size); ints / None unchanged."""
    if isinstance(x, float):
        if not math.isfinite(x) or x == 0.0:
            return x if math.isfinite(x) else str(x)
        return float(f"{x:.{SIG_DIGITS}g}")
    return x


def _rl(xs):
    return [_r(float(v)) for v in xs]


# ---------------------------------------------------------------------------------------------------------
# extraction (torch, CPU)
# ---------------------------------------------------------------------------------------------------------

def _torch():
    import torch
    return torch


def _load_pt(path, mmap=True):
    torch = _torch()
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=mmap)
    except RuntimeError:  # pre-zipfile pickle: no mmap
        return torch.load(path, map_location="cpu", weights_only=False)


def _desc(x):
    torch = _torch()
    if torch.is_tensor(x):
        return {"shape": [int(d) for d in x.shape], "dtype": str(x.dtype).replace("torch.", "")}
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if isinstance(x, (list, tuple)):
        return [_desc(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _desc(v) for k, v in x.items()}
    return type(x).__name__


def _leaves(x):
    torch = _torch()
    if torch.is_tensor(x):
        return [x]
    if isinstance(x, (list, tuple)):
        return [t for v in x for t in _leaves(v)]
    if isinstance(x, dict) and "_skipped" not in x:
        return [t for v in x.values() for t in _leaves(v)]
    return []


def _lc():
    sys.path.insert(0, HERE) if HERE not in sys.path else None
    import layer_capture
    return layer_capture


def step_seq_lens(extra):
    """[seq_len] of a captured step (several caches: the step's seq_lens; legacy / sglang: the windows')."""
    ex = extra or {}
    sl = ex.get("seq_lens")
    if isinstance(ex.get("kv_caches"), list) and sl is not None:
        return [int(v) for v in (sl.tolist() if hasattr(sl, "tolist") else sl)]
    kws = ex.get("kv_window")
    if kws:
        return [int(kw["seq_len"]) for kw in kws]
    if isinstance(ex.get("kv_caches"), list):
        for e in ex["kv_caches"]:
            if isinstance(e, dict) and e.get("kv_window"):
                return [int(kw["seq_len"]) for kw in e["kv_window"]]
    if sl is not None:
        return [int(v) for v in (sl.tolist() if hasattr(sl, "tolist") else sl)]
    return []


def nearest_bucket(seq_len, buckets):
    """The context bucket b a decode step at ``seq_len`` belongs to: the largest b <= seq_len - 1 (a capture
    drives b + 1, b + 2, ... per bucket), else the smallest."""
    if not buckets:
        return None
    below = [b for b in buckets if b <= seq_len - 1]
    return max(below) if below else min(buckets)


def arg_roles(steps, call_names=None):
    """Role of every positional layer arg over the captured steps: ``positions`` (an integer arg equal to the
    step's seq_lens - 1 everywhere), ``ids`` (another integer tensor), ``act`` (a floating tensor), ``none`` (None
    everywhere), ``other``."""
    torch = _torch()
    n = max((len(s.get("args") or []) for s in steps), default=0)
    roles = []
    for j in range(n):
        vals = [(s.get("args") or [None] * n)[j] if j < len(s.get("args") or []) else None for s in steps]
        if all(v is None for v in vals):
            roles.append("none")
            continue
        ts = [v for v in vals if torch.is_tensor(v)]
        if len(ts) != len(vals):
            roles.append("other")
            continue
        if all(t.is_floating_point() for t in ts):
            roles.append("act")
            continue
        if all(not t.is_floating_point() and t.dtype != torch.bool for t in ts):
            pos = True
            for s, t in zip(steps, ts):
                sl = step_seq_lens(s.get("extra"))
                if not sl or t.numel() != len(sl) or [int(v) for v in t.reshape(-1).tolist()] != [x - 1 for x in sl]:
                    pos = False
                    break
            roles.append("positions" if pos else "ids")
            continue
        roles.append("other")
    if call_names and len(call_names) == n:
        pass  # names are recorded alongside in layer.json
    return roles


class _Acc:
    """Running sum of squares / amax / count of a float tensor, per channel (last dim) and in total."""

    def __init__(self):
        self.ss = None
        self.s1 = None
        self.n = 0
        self.amax = 0.0
        self.tot_ss = 0.0
        self.tot_n = 0
        self.row_shape = None

    def add(self, t, channels=True):
        torch = _torch()
        x = t.detach().float()
        if not x.numel():
            return
        self.row_shape = tuple(int(d) for d in x.shape[1:]) if x.dim() >= 2 else ()
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        self.amax = max(self.amax, float(x.abs().max()))
        self.tot_ss += float(x.double().pow(2).sum())
        self.tot_n += x.numel()
        if channels and x.dim() >= 1:
            # per element of one token's row (all dims but the token dim 0): a multi-stream arg [w, 4, H]
            # keeps each stream's scale, a hidden [w, H] its per-channel outliers
            flat = (x.reshape(x.shape[0], -1) if x.dim() >= 2 else x.reshape(-1, 1)).double()
            ss, s1 = flat.pow(2).sum(0), flat.sum(0)
            if self.ss is None or self.ss.shape != ss.shape:
                self.ss, self.s1, self.n = ss, s1, flat.shape[0]
            else:
                self.ss += ss
                self.s1 += s1
                self.n += flat.shape[0]

    def summary(self, channels=False):
        out = {"rms": _r(math.sqrt(self.tot_ss / self.tot_n)) if self.tot_n else None, "amax": _r(self.amax),
               "n": self.tot_n}
        if channels and self.ss is not None and self.n:
            out["channel_rms"] = _rl((self.ss / self.n).sqrt().tolist())
            # the first moment too: a residual stream's massive activations keep their sign token after token
            # (MiMo full_moe: 91 % of the residual's energy, 99 % of the MoE input's is the per-channel mean)
            out["channel_mean"] = _rl((self.s1 / self.n).tolist())
            out["row_shape"] = list(self.row_shape) if self.row_shape is not None else None
        return out


REPLICATED_REL = 1e-2


def cross_rank_rel_diff(refs, getter):
    """max over steps and ranks of max|x_r - x_0| / max|x_0| for ``getter(step)`` (0.0 when every rank holds
    the same value; None when a tensor is missing or changes shape on a rank)."""
    torch = _torch()
    worst = 0.0
    base = refs[0]["steps"]
    for ref in refs[1:]:
        for s0, s in zip(base, ref["steps"]):
            a, b = getter(s0), getter(s)
            if torch.is_tensor(a) and torch.is_tensor(b):
                if a.shape != b.shape:
                    return None
                if torch.equal(a, b):
                    continue
                af, bf = a.float(), b.float()
                den = float(af.abs().max()) or 1.0
                worst = max(worst, float((bf - af).abs().max()) / den)
            elif (a is None) != (b is None):
                return None
    return worst


def _replicated(refs, getter):
    """True when ``getter(step)`` is the same on every rank up to all-reduce rounding (relative difference at
    most ``REPLICATED_REL``): the layer input is replicated over TP (a per-rank partial differs by O(1))."""
    d = cross_rank_rel_diff(refs, getter)
    return d is not None and d <= REPLICATED_REL


def value_format(entry, meta):
    """The element format of a cache's pages as the generator fills them: ``bf16`` / ``fp16`` / ``fp32`` /
    ``fp8_e4m3fnuz`` / ``fp8_e4m3fn`` (uint8 codes of a plain per-tensor fp8 cache, the platform's fp8:
    gfx94x -> fnuz) or ``bytes:<record format>`` (packed records: not generated)."""
    pages = next((kw.get("pages") for kw in entry.get("kv_window") or [] if kw.get("pages") is not None), None)
    name = str(getattr(pages, "dtype", entry.get("kv_cache_dtype") or "")).replace("torch.", "")
    plain = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32", "float8_e4m3fnuz": "fp8_e4m3fnuz",
             "float8_e4m3fn": "fp8_e4m3fn"}
    if name in plain:
        return plain[name]
    spec = entry.get("spec") if isinstance(entry.get("spec"), dict) else {}
    cds = str(spec.get("cache_dtype_str") or "")
    regime_kv = str(((meta.get("regime") or {}).get("kv_cache_dtype")) or "")
    if name == "uint8" and cds in ("", "fp8", "fp8_e4m3") and (cds or regime_kv in ("fp8", "fp8_e4m3")) \
            and not spec.get("state_content_bytes"):
        gfx = str(meta.get("gfx") or "")
        return "fp8_e4m3fnuz" if gfx.startswith("gfx94") else "fp8_e4m3fn"
    return f"bytes:{cds or name}"


def decode_pages(pages, fmt):
    """float32 values of captured pages in ``fmt`` (None for packed byte records)."""
    torch = _torch()
    if fmt.startswith("bytes"):
        return None
    if fmt in ("bf16", "fp16", "fp32") or pages.is_floating_point():
        return pages.float()
    dt = {"fp8_e4m3fnuz": torch.float8_e4m3fnuz, "fp8_e4m3fn": torch.float8_e4m3fn}[fmt]
    return pages.contiguous().view(dt).float()


def _full_blocks(kw, block_size, tokens_per_entry=1):
    """Indices of the window's pages that hold only tokens written before this step (every block before the
    one of position seq_len - 1)."""
    pages = kw.get("pages")
    if pages is None or not pages.shape[0]:
        return []
    last = (int(kw["seq_len"]) - 1) // int(block_size)
    first = int(kw.get("first_block") or 0)
    return list(range(0, max(0, min(pages.shape[0], last - first))))


# PORT (MKUT8 T07; family sglang_dsa_decoder pool index_k, path_hint self_attn.attn_mqa.index_k): an SGLang DSA layer's
# own index-K cache as its own facts/kv.json cache. Read from the capture: the recorder (layer_capture_sglang
# kv_window_extra) puts the live NSA pool's get_index_k_with_scale_buffer geometry into extra["index_k"] (layer_id,
# page_size = pool.index_page_size, page_bytes, dtype) and every window's index_k_pages ([pages, page_bytes]).
DSA_INDEX_DIM, DSA_INDEX_SCALE = 128, 4             # == fw_sglang_r1.DSA_INDEX_DIM / DSA_INDEX_SCALE (fp8 key + fp32 scale)
DSA_INDEX_FMT = "bytes:sglang_dsa_index_k_fp8_fp32scale"     # == fw_sglang_r1.DSA_INDEX_FMT (the hook's kv_format)
INDEX_K_SUFFIX = "index_k"


def index_k_cache_fact(e, refs, main):
    """The facts/kv.json record of the index-K cache that rides on the captured SGLang cache record ``e`` (None when
    the capture recorded none): key / path ``<main path>.index_k``, one entry per token row of an index page of
    ``page_size`` tokens, page = ``page_bytes`` uint8 (fp8 key rows then fp32 scales). value_format: the packed DSA
    format when the page is exactly ``page_size * (128 + 4)`` bytes of uint8 (the same byte test as
    fw_sglang_r1.index_k_layout_of), else ``bytes:<dtype>`` (never judged as a plain code)."""
    g = e.get("index_k") if isinstance(e, dict) else None
    if not isinstance(g, dict):
        return None
    pages = None
    n_pages = 0
    for ref in refs:
        for s in ref["steps"]:
            ent = next((x for x in _lc().kv_entries(s.get("extra"))
                        if (x.get("key") or x.get("attn_module")) == main["key"]), None)
            for kw in (ent or {}).get("kv_window") or []:
                p = kw.get("index_k_pages")
                if p is not None:
                    pages = p if pages is None else pages
                    n_pages += int(p.shape[0])
    ps, pb = int(g.get("page_size") or 0), int(g.get("page_bytes") or 0)
    dt = str(g.get("dtype") or (pages.dtype if pages is not None else "")).replace("torch.", "")
    fmt = DSA_INDEX_FMT if dt == "uint8" and ps > 0 and pb == ps * (DSA_INDEX_DIM + DSA_INDEX_SCALE) \
        else f"bytes:{dt or 'unknown'}"
    path = f"{main['path']}.{INDEX_K_SUFFIX}"
    return {"key": path, "path": path, "legacy": bool(main.get("legacy")), "framework": main.get("framework"),
            "layer_name": None, "attn_module": main.get("attn_module"), "registered_by_prefix": False,
            "block_size": ps or None, "kv_block_dim": 0, "window": None, "window_source": None,
            "tokens_per_entry": 1, "entries_per_block": ps or None, "seq_lens_source": main.get("seq_lens_source"),
            "page_shape": [int(x) for x in pages.shape[1:]] if pages is not None else ([pb] if pb else None),
            "page_dtype": str(pages.dtype).replace("torch.", "") if pages is not None else dt or None,
            "kv_cache_dtype": dt or None, "value_format": fmt, "spec": None, "cls": None, "metadata_cls": None,
            "scales": {}, "index_layer_id": g.get("layer_id"), "index_page_bytes": pb or None,
            "captured_pages": n_pages, "source": "capture extra.index_k (live pool get_index_k_with_scale_buffer)"}


def kv_facts(refs, meta):
    """facts/kv.json: per cache of the first step the replay geometry, and the per-page-position value
    profile (RMS over the full blocks of every captured window, per element of the page; packed records: none)."""
    lc = _lc()
    torch = _torch()
    ex0 = (refs[0]["steps"][0] or {}).get("extra") or {}
    multi = lc.is_multi_cache(ex0)
    caches = []
    for e in lc.kv_entries(ex0):
        if not isinstance(e, dict) or e.get("status") == "no_cache":
            if isinstance(e, dict):
                caches.append({"key": e.get("key"), "path": e.get("path"), "status": e.get("status"),
                               "spec": _desc(e.get("spec"))})
            continue
        pages = next((kw.get("pages") for kw in e.get("kv_window") or [] if kw.get("pages") is not None), None)
        fmt = value_format(e, meta)
        rec = {"key": e.get("key") or e.get("attn_module"),       # an SGLang record has no layer_name
               "path": e.get("path"), "legacy": bool(e.get("legacy")), "framework": e.get("framework"),
               "layer_name": e.get("layer_name"), "attn_module": e.get("attn_module"),
               "registered_by_prefix": bool(e.get("registered_by_prefix")),
               "block_size": int(e["block_size"]) if e.get("block_size") else None,
               "kv_block_dim": int(e.get("kv_block_dim") or 0),
               "window": e.get("window"), "window_source": e.get("window_source"),
               "tokens_per_entry": int(e.get("tokens_per_entry") or 1),
               "entries_per_block": int(e["entries_per_block"]) if e.get("entries_per_block") else None,
               "seq_lens_source": e.get("seq_lens_source"),
               "page_shape": [int(x) for x in pages.shape[1:]] if pages is not None else None,
               "page_dtype": str(pages.dtype).replace("torch.", "") if pages is not None else None,
               "kv_cache_dtype": e.get("kv_cache_dtype"), "value_format": fmt,
               "spec": _desc(e.get("spec")), "cls": e.get("cls"), "metadata_cls": e.get("metadata_cls"),
               "scales": {k: _r(float(e[k])) for k in ("k_scale", "v_scale", "q_scale", "prob_scale")
                          if torch.is_tensor(e.get(k)) and e[k].numel() == 1}}
        if isinstance(e.get("state_layout"), list):
            # a Mamba-style state page: the in-page layout of its states (fuse_gate: mk_guard.json span)
            rec["state_layout"] = e["state_layout"]
        if e.get("state_cache"):
            # PORT (OLD efb9aa57 facts.py:kv_facts, MKSYNC): a Mamba-style state cache (layer_capture: its md keeps no
            # block table; only a hybrid model has one, every other kv.json is unchanged): the vllm_tv hybrid control
            # plan selects / excludes by it
            rec["state"] = True
        # the decoded value profile over every rank's and step's full blocks
        prof_ss, prof_s1, prof_n, amax = None, None, 0, 0.0
        if not fmt.startswith("bytes"):
            for ref in refs:
                for s in ref["steps"]:
                    ent = next((x for x in lc.kv_entries(s.get("extra"))
                                if (x.get("key") or x.get("attn_module")) == rec["key"]), None)
                    for kw in (ent or {}).get("kv_window") or []:
                        idx = _full_blocks(kw, rec["block_size"] or 1, rec["tokens_per_entry"])
                        if not idx:
                            continue
                        v = decode_pages(kw["pages"][idx], fmt)
                        v = torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0).double()
                        ss, s1 = v.pow(2).sum(0), v.sum(0)
                        prof_ss = ss if prof_ss is None else prof_ss + ss
                        prof_s1 = s1 if prof_s1 is None else prof_s1 + s1
                        prof_n += v.shape[0]
                        amax = max(amax, float(v.abs().max()))
        if prof_ss is not None and prof_n:
            prof = (prof_ss / prof_n).sqrt()
            rec["value_profile"] = {"shape": list(prof.shape), "rms": _rl(prof.reshape(-1).tolist()),
                                    "mean": _rl((prof_s1 / prof_n).reshape(-1).tolist()),
                                    "amax": _r(amax), "blocks": prof_n}
        caches.append(rec)
        ik = index_k_cache_fact(e, refs, rec)       # PORT (MKUT8 T07): an SGLang DSA layer's own index-K cache
        if ik is not None:
            caches.append(ik)
    return {"schema": SCHEMA, "multi_cache": bool(multi), "caches": caches,
            "seq_lens_source": ex0.get("seq_lens_source") if multi else None}


def _bucket_steps(ref, buckets):
    out = {}
    for i, s in enumerate(ref["steps"]):
        sl = step_seq_lens(s.get("extra"))
        b = nearest_bucket(sl[0], buckets) if sl else None
        out.setdefault(b, []).append(i)
    return out


def act_facts(refs, meta, roles, buckets):
    """facts/act_stats.json (see the module docstring)."""
    torch = _torch()
    steps0 = refs[0]["steps"]
    n_args = len(roles)
    args = []
    for j in range(n_args):
        get = (lambda s, j=j: (s.get("args") or [None] * (j + 1))[j] if j < len(s.get("args") or []) else None)
        diff = cross_rank_rel_diff(refs, get)
        rep = diff is not None and diff <= REPLICATED_REL
        rec = {"index": j, "role": roles[j], "replicated": bool(rep),
               "cross_rank_rel_diff": _r(float(diff)) if diff is not None else None}
        t0 = next(((s.get("args") or [])[j] for s in steps0 if j < len(s.get("args") or [])), None)
        if torch.is_tensor(t0):
            rec.update(shape=[int(d) for d in t0.shape], dtype=str(t0.dtype).replace("torch.", ""))
        if roles[j] == "act":
            groups = {}
            for r, ref in enumerate(refs if not rep else refs[:1]):
                acc = _Acc()
                for s in ref["steps"]:
                    a = s.get("args") or []
                    if j < len(a) and torch.is_tensor(a[j]):
                        acc.add(a[j])
                groups[str(r) if not rep else "all"] = acc.summary(channels=True)
            rec["profile"] = groups
        elif roles[j] == "ids":
            vals = torch.cat([(s.get("args") or [])[j].reshape(-1).long() for s in steps0
                              if j < len(s.get("args") or []) and torch.is_tensor((s.get("args") or [])[j])])
            rec["ids"] = {"min": int(vals.min()), "max": int(vals.max())} if vals.numel() else {}
        args.append(rec)
    kwargs = sorted({k for s in steps0 for k in (s.get("kwargs") or {})})
    per_bucket = {}
    for b, idxs in sorted(_bucket_steps(refs[0], buckets).items(), key=lambda kv: (kv[0] is None, kv[0])):
        ent = {"steps": idxs, "args": {}, "out": {}, "boundaries": {}}
        accs_a, accs_o, accs_b = {}, {}, {}
        for i in idxs:
            s = steps0[i]
            for j, t in enumerate(s.get("args") or []):
                if torch.is_tensor(t) and t.is_floating_point():
                    accs_a.setdefault(j, _Acc()).add(t, channels=False)
            for k, t in enumerate(_leaves(s.get("out"))):
                if t.is_floating_point():
                    accs_o.setdefault(k, _Acc()).add(t, channels=False)
            for name, calls in (s.get("boundaries") or {}).items():
                for c, call in enumerate(calls or []):
                    for k, t in enumerate(_leaves(call.get("out"))):
                        if t.is_floating_point():
                            accs_b.setdefault((name, c, k), _Acc()).add(t, channels=False)
        ent["args"] = {str(j): a.summary() for j, a in sorted(accs_a.items())}
        ent["out"] = {str(k): a.summary() for k, a in sorted(accs_o.items())}
        for (name, c, k), a in sorted(accs_b.items()):
            ent["boundaries"].setdefault(name, {}).setdefault(str(c), {})[str(k)] = a.summary()
        per_bucket[str(b)] = ent
    pools = {}
    io = meta.get("io") or {}
    for r in io.get("args") or []:
        pol = r.get("draw") or {}
        if r.get("role") == "carried" and pol.get("kind") == "resample":
            j = int(r["index"])
            rows = []
            for s in steps0:
                a = s.get("args") or []
                t = a[j] if j < len(a) else (s.get("kwargs") or {}).get(r.get("name"))
                if torch.is_tensor(t) and t.dim() >= 1:
                    rows += [_rl(x.reshape(-1).tolist()) for x in t.float().reshape(-1, *t.shape[1:])]
            pools[str(j)] = {"row_shape": [int(d) for d in t.shape[1:]] if torch.is_tensor(t) else None,
                             "rows": rows}
    return {"schema": SCHEMA, "args": args, "kwargs": kwargs, "buckets": per_bucket, "pools": pools,
            "source": "reference_io/rank*.pt (migrated)"}


def mt_step_cases(ref):
    """{step index: ``ref["mk_cases"]`` entry} of an MT reference (``mt_cases.REF_KEY``), {} for any other."""
    out = {}
    for e in (ref or {}).get("mk_cases") or []:
        if isinstance(e, dict):
            for i in range(int(e.get("first_step", 0)), int(e.get("first_step", 0)) + int(e.get("steps", 0))):
                out[i] = e
    return out


def steps_facts(ref, buckets, meta=None):
    """facts/steps.json. ``meta`` declaring MT (``is_mt_meta``): see ``MT_BUCKET_RULE``; every other task's steps
    exactly as before."""
    mt = is_mt_meta(meta)
    idx = mt_step_cases(ref) if mt else {}
    dsv4 = mt and is_sgl_dsv4_meta(meta)     # SGL_DSV4_MT_BUCKET_RULE (opt-in): its verify steps' P + 1
    out = []
    for i, s in enumerate(ref["steps"]):
        sl = step_seq_lens(s.get("extra"))
        if not mt:
            out.append({"index": i, "seq_lens": sl, "width": len(sl),
                        "bucket": nearest_bucket(sl[0], buckets) if sl else None,
                        "boundary_calls": {n: len(c or []) for n, c in (s.get("boundaries") or {}).items()}})
            continue
        e = idx.get(i) or {}
        q = int(e.get("Q") or 1)
        r = int(e.get("R") or len(sl or []))
        phase = e.get("phase") or "decode"
        hist = 1 if dsv4 and phase == _mt().VERIFY else 0
        out.append({"index": i, "seq_lens": sl, "width": len(sl or []),
                    "bucket": nearest_bucket(max(sl) + hist, buckets) if sl else None,
                    "boundary_calls": {n: len(c or []) for n, c in (s.get("boundaries") or {}).items()},
                    "case": e.get("sig"), "phase": phase, "num_reqs": r, "q_per_req": q,
                    "tokens": int(e.get("T") or r * q)})
    res = {"schema": SCHEMA, "n_steps": len(out), "steps": out}
    if mt:
        res["bucket_rule"] = SGL_DSV4_MT_BUCKET_RULE if dsv4 else MT_BUCKET_RULE
    return res


def runs_of(steps):
    """[(bucket, width, n consecutive steps)] of a captured step list (one decode request per run). A step chains
    onto the previous run when every request advanced by its ``q_per_req`` tokens (absent: 1, a decode step: every
    step of a task frozen before MT) and, for an MT step, it belongs to the same ``case``."""
    runs = []
    for s in steps:
        key = (s["bucket"], s["width"], s.get("case"))
        q = int(s.get("q_per_req") or 1)
        if runs and runs[-1][0] == key and s["seq_lens"] and runs[-1][2] and \
                [x + q for x in runs[-1][2]] == s["seq_lens"]:
            runs[-1][1] += 1
            runs[-1][2] = s["seq_lens"]
            continue
        runs.append([key, 1, s["seq_lens"]])
    return [(k[0], k[1], n) for k, n, _ in runs]


def mt_runs_of(steps):
    """The runs of an MT task's steps (``runs_of``'s chaining) as workload.json records: ``{"ctx", "width",
    "steps", "sig", "phase", "num_reqs", "q_per_req"}``."""
    runs = []
    for s in steps:
        key = (s["bucket"], s["width"], s.get("case"))
        q = int(s.get("q_per_req") or 1)
        if runs and runs[-1]["_key"] == key and s["seq_lens"] and runs[-1]["_sl"] and \
                [x + q for x in runs[-1]["_sl"]] == s["seq_lens"]:
            runs[-1]["steps"] += 1
            runs[-1]["_sl"] = s["seq_lens"]
            continue
        runs.append({"_key": key, "_sl": s["seq_lens"], "ctx": s["bucket"], "width": s["width"], "steps": 1,
                     "sig": s.get("case"), "phase": s.get("phase") or "decode",
                     "num_reqs": s.get("num_reqs", s["width"]), "q_per_req": q})
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in runs]


SMALL_EXACT = 65536            # elements: a smaller weight tensor is kept as its values (norms, biases, scales)
HIST_MAX_VALUES = 4096         # a larger integer tensor is seeded from its value histogram up to this many values


def _weight_record(t):
    """facts/weight_stats.json record of one loaded (post-processed) weight tensor: ``exact`` values (small
    tensors), ``slices`` (float: mean / std per dim-0 slice), or ``hist`` (bytes / fp8 codes / integers: the
    value histogram, so every seeded code is one the real tensor holds)."""
    torch = _torch()
    rec = {"shape": [int(d) for d in t.shape], "dtype": str(t.dtype).replace("torch.", "")}
    x = t.detach().cpu().contiguous()
    if x.numel() <= SMALL_EXACT:
        v = x.view(torch.uint8) if x.dtype in (torch.float8_e4m3fnuz, torch.float8_e4m3fn) else x
        rec.update(policy="exact", values=(v.float().reshape(-1).tolist() if v.is_floating_point() else
                                           v.reshape(-1).tolist()), view="uint8" if v is not x else None)
        return rec
    if x.dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        f = x.float().reshape(x.shape[0], -1) if x.dim() >= 2 else x.float().reshape(1, -1)
        rec.update(policy="slices", mean=_rl(f.mean(1).tolist()), std=_rl(f.std(1, unbiased=False).tolist()))
        return rec
    b = x.view(torch.uint8) if x.element_size() == 1 else x
    vals, cnt = torch.unique(b.reshape(-1), return_counts=True)
    if vals.numel() > HIST_MAX_VALUES:
        rec.update(policy="unsupported", why=f"{vals.numel()} distinct values")
        return rec
    rec.update(policy="hist", view="uint8" if b is not x else None,
               values=[int(v) for v in vals.tolist()], counts=[int(c) for c in cnt.tolist()])
    return rec


def weight_stats(task, ranks=None):
    """facts/weight_stats.json: per rank, every tensor of ``layer_weights/rank{r}.pt`` by kind (``_weight_record``),
    plus the payload's ``ctor_skipped`` (what the constructor supplies). Reads the weight dump (mmap)."""
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    ranks = list(range(int(meta.get("tp") or 1))) if ranks is None else ranks
    out = {"schema": SCHEMA, "small_exact": SMALL_EXACT, "ranks": {}}
    for r in ranks:
        p = _load_pt(os.path.join(task, "layer_weights", f"rank{r}.pt"))
        rec = {k: {n: _weight_record(t) for n, t in (p.get(k) or {}).items() if hasattr(t, "dtype")}
               for k in ("params", "buffers", "attrs", "deep")}
        rec["ctor_skipped"] = list(p.get("ctor_skipped") or [])
        out["ranks"][str(r)] = rec
    return out


def migrate(task, out=None, ranks=None, refs=None):
    """Write every fact of a UT-lite prefix task into ``out`` (default ``<task>/facts``) from ``refs``: the per-rank
    live references the in-process truncated model recorded, in memory (nothing is read from reference_io)."""
    task = os.path.abspath(task)
    out = os.path.abspath(out or facts_dir(task))
    sys.path.insert(0, HERE) if HERE not in sys.path else None
    import types     # PORT: contract_draft's two readings are in this module (below), not an import
    CD = types.SimpleNamespace(_capture_summary_read=_capture_summary_read, _sglang_capture=_sglang_capture)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    tp = int(meta.get("tp") or 1)
    ranks = list(range(tp)) if ranks is None else ranks
    if not refs:
        raise ValueError(f"{task}: migrate needs the live references (refs)")
    written = {}
    # 1. the exact contract_draft readings
    cap = CD._capture_summary_read(refs[0])
    if is_sgl_dsv4_meta(meta):
        # SGLang DeepSeek-V4 only: the recorded mHC calls (hc_pre / hc_post, step key hc_calls) for the contract's
        # boundary projection (RECONCILE_D R3); every other task's capture_summary.json unchanged
        hc = hc_calls_summary(refs[0])
        if hc is not None:
            cap[HC_CALLS_KEY] = hc
    _write_json(os.path.join(out, "capture_summary.json"), cap)
    written["capture_summary"] = True
    fw = ((meta.get("framework") or {}).get("name")) or ((meta.get("regime") or {}).get("framework")) or "vllm"
    if fw == "sglang":
        # the same reading of the live reference's rank 0
        sc = CD._sglang_capture(task, refs[0])
        keep = {k: v for k, v in (sc.get("extra") or {}).items()
                if v is None or isinstance(v, (bool, int, float, str, list))}
        _write_json(os.path.join(out, "sglang_capture.json"),
                    {"stream_in": _desc(sc.get("stream_in") or {}), "stream_out": _desc(sc.get("stream_out") or {}),
                     "layer_flags": _desc(sc.get("layer_flags") or {}), "extra": _desc(keep)})
        written["sglang_capture"] = True
    # 2. the live-reference facts
    ref0 = refs[0]
    lc = _lc()
    buckets = [int(b) for b in meta.get("context_buckets") or []]
    roles = arg_roles(ref0["steps"], ref0.get("call_names"))
    s0 = ref0["steps"][0]
    _write_json(os.path.join(out, "layer.json"), {
        "schema": SCHEMA, "layer": ref0.get("layer"), "layer_index": ref0.get("layer_index"),
        "boundaries": list(ref0.get("boundaries") or []), "call_names": ref0.get("call_names"),
        "top_keys": sorted(ref0.keys()), "step_keys": sorted(s0.keys()),
        "args": _desc(list(s0.get("args") or [])), "kwargs": _desc(dict(s0.get("kwargs") or {})),
        "out": _desc(s0.get("out")), "arg_roles": roles,
        "boundary_args": _desc({n: [{"args": c.get("args"), "kwargs": c.get("kwargs")} for c in calls or []]
                                for n, calls in (s0.get("boundaries") or {}).items()}),
        "stream_in": _desc(s0.get("stream_in")), "stream_out": _desc(s0.get("stream_out"))})
    _write_json(os.path.join(out, "framework.json"), {"schema": SCHEMA, **_desc(ref0.get("framework") or {})})
    _write_json(os.path.join(out, "kv.json"), kv_facts(refs, meta))
    decl = lc.index_set_declaration(ref0) if hasattr(lc, "index_set_declaration") else {}
    _write_json(os.path.join(out, "index_sets.json"), {"schema": SCHEMA, "declaration": decl or {}})
    _write_json(os.path.join(out, "act_stats.json"), act_facts(refs, meta, roles, buckets))
    st = steps_facts(ref0, buckets, meta)
    _write_json(os.path.join(out, "steps.json"), st)
    spec = _json(os.path.join(task, "freeze_spec.json"), {}) or {}
    runs = runs_of(st["steps"])
    wl = {
        "schema": SCHEMA, "contexts": buckets, "widths": [int(w) for w in meta.get("widths") or [1]],
        "runs": [{"ctx": b, "width": w, "steps": n} for b, w, n in runs],
        "capture_steps": spec.get("steps"), "workload": meta.get("workload"),
        "weighting": "observed" if meta.get("workload") else "uniform"}
    if is_mt_meta(meta):
        # MT: the runs name their case (only such tasks; every other workload.json unchanged)
        wl["runs"] = mt_runs_of(st["steps"])
        wl["phases"] = list(_mt().phases_of(meta))
    _write_json(os.path.join(out, "workload.json"), wl)
    written.update({k: True for k in ("layer", "framework", "kv", "index_sets", "act_stats", "steps", "workload")})
    T = _topk_out()
    if T is not None and T.ref_own(ref0.get("steps") or []):     # PORT: no topk_out.py = no returned top-k here
        # U3: the layer's own returned top-k (only such a task gets the file: every other task's facts unchanged)
        # an r1 task: the r1 registry's top-k facts (verify steps: R x Q rows, GLM-I4); every other task as before
        r1 = _r1_facts(meta, task)
        fct = (r1.topk_facts_of_refs(refs, T.declared(meta)) if r1 is not None
               else T.facts_of_refs(refs, T.declared(meta)))
        _write_json(os.path.join(out, f"{T.FACT}.json"), fct)
        written[T.FACT] = True
    return {"ok": True, "out": out, "written": sorted(written), "ranks": ranks}


# ---------------------------------------------------------------------------------------------------------
# facts/verify.json (MT, target_verify)
# ---------------------------------------------------------------------------------------------------------

VERIFY_FACT = "verify"
# what the framework's verify batch says about its seq_lens (PLAN_B §1): SGLang passes the prefix P (the backend adds
# Q), vLLM's CommonAttentionMetadata.seq_lens holds P + Q
SEQ_LENS_SEMANTICS = {"sglang": "prefix_excl_q", "vllm": "prefix_plus_q"}
GAMMA_ALGORITHMS = ("DSPARK", "DFLASH")     # num_draft_tokens == gamma (block size) + 1
# the algorithm a worker runs for a declared (serve-flag) spelling other than itself: SGLang resolves NEXTN / EAGLE to
# EAGLE, or FROZEN_KV_MTP for a Gemma4 assistant draft (arg_groups/speculative_hook.py; spec_registry NEXTN alias)
SPEC_ALGO_RESOLVES = {"NEXTN": ("EAGLE", "FROZEN_KV_MTP"), "EAGLE": ("FROZEN_KV_MTP",)}
VERIFY_WORKER_KEYS = ("spec_algorithm", "q_per_req", "topk", "ragged_verify_mode", "seq_lens_semantics")
VERIFY_WORKER_KEYS_FW = {"sglang": ("spec_input_class",)}    # + the framework's own (vLLM has no spec input class)
# vLLM target_verify generation tv1 (cases_vllm_tv; == its META_KEY / GEN / SPEC_SOURCE_* / ALLOWED_METHODS, a test
# pins them): the extra facts/verify.json rules of a task that declares ``meta.vllm_tv`` (DESIGN 2.6), without
# loading the registry (stdlib only here)
VLLM_TV_META_KEY = "vllm_tv"
VLLM_TV_GENERATION = "tv1"
VLLM_SPEC_SOURCE_ENGINE = "engine_args"      # a capture's SpeculativeConfig: the deployed engine-args one
VLLM_SPEC_SOURCE_VEHICLE = "vehicle"         # the vehicle's own: a handback other-Q variant only (2.12)
# == fw_vllm_verify.METHOD_ALIASES (a test pins the keys / values): a declared / live speculative method -> vLLM's
# SpeculativeConfig.method; every vLLM MTP model type (``*_mtp``, vllm/config/speculative.py MTPModelTypes) folds to mtp
VLLM_MTP_METHODS = {"nextn": "mtp", "mtp": "mtp", "frozen_kv_mtp": "mtp", "eagle": "eagle", "eagle3": "eagle3",
                    "dspark": "dspark", "dflash": "dflash", "standalone": "draft_model", "ngram": "ngram"}
VLLM_MTP_SUFFIX = "_mtp"


def verify_path(task):
    return os.path.join(facts_dir(task), f"{VERIFY_FACT}.json")


def _fw_name(meta):
    m = meta or {}
    return ((m.get("framework") or {}).get("name")) or ((m.get("regime") or {}).get("framework")) or "vllm"


def _verify_grid(meta):
    M = _mt()
    return [e for e in M.deploy_grid(meta) if e["phase"] == M.VERIFY]


def needs_verify(meta):
    """True for a task whose ``meta.mt.phases`` holds ``target_verify``: its facts must hold ``verify.json``."""
    return is_mt_meta(meta) and _mt().VERIFY in _mt().phases_of(meta)


def vllm_tv_declared(meta):
    """``meta.vllm_tv.generation`` is this tree's vLLM target_verify generation (cases_vllm_tv.declared)."""
    b = (meta or {}).get(VLLM_TV_META_KEY)
    return isinstance(b, dict) and b.get("generation") == VLLM_TV_GENERATION


def vllm_tv_decode_variant(meta):
    """A declared vLLM tv task's DECODE handback variant (``meta.vllm_tv.variant.phases == ["decode"]``, 2.12): it
    keeps the frozen task's facts/verify.json as evidence (no meta.mt.verify, not checked against it)."""
    if not vllm_tv_declared(meta):
        return False
    var = meta[VLLM_TV_META_KEY].get("variant")
    return isinstance(var, dict) and var.get("phases") == [_mt().DECODE]


def vllm_fold(method):
    """vLLM's speculative method for a declared / live method name (stdlib twin of fw_vllm_verify.vllm_method's
    folding, without its vLLM membership check): lower-cased, ``VLLM_MTP_METHODS`` aliases, every ``*_mtp`` model
    type -> ``mtp``. '' for an empty name."""
    m = str(method or "").strip().lower()
    m = VLLM_MTP_METHODS.get(m, m)
    return "mtp" if m.endswith(VLLM_MTP_SUFFIX) else m


def vllm_source_problems(body, meta, pre="facts/verify.json"):
    """The speculative-config source of a vLLM tv task's facts (2.5 / 2.6 / 2.12): ``speculative_config_source ==
    "engine_args"`` and ``regime.engine.speculative_config`` present -- unless the body is a handback OTHER-Q variant
    (``source.handback_variant`` with a frozen Q != the task's Q), where ``"vehicle"`` (the dropped engine config)
    is accepted too. ``meta``'s Q: meta.mt.verify.q_per_req, else (decode variant) ``vllm_tv.variant.frozen_q``."""
    v = ((_mt().mt_of(meta) or {}).get("verify") or {}) if (meta or {}).get("mt") is not None else {}
    q = v.get("q_per_req")
    if q is None and vllm_tv_decode_variant(meta):
        q = meta[VLLM_TV_META_KEY]["variant"].get("frozen_q")
    hv = ((body or {}).get("source") or {}).get("handback_variant")
    other_q = isinstance(hv, dict) and hv.get("frozen_q_per_req") is not None and q is not None \
        and hv.get("frozen_q_per_req") != q
    src = (body or {}).get("speculative_config_source")
    eng = (((meta or {}).get("regime") or {}).get("engine")) or {}
    out = []
    if other_q:
        if src not in (VLLM_SPEC_SOURCE_ENGINE, VLLM_SPEC_SOURCE_VEHICLE):
            out.append(f"{pre}: speculative_config_source {src!r} (a handback variant at q_per_req {q}, frozen "
                       f"{hv.get('frozen_q_per_req')}: {VLLM_SPEC_SOURCE_ENGINE!r} or {VLLM_SPEC_SOURCE_VEHICLE!r})")
        return out
    if src != VLLM_SPEC_SOURCE_ENGINE:
        out.append(f"{pre}: speculative_config_source {src!r} != {VLLM_SPEC_SOURCE_ENGINE!r} (a vLLM tv capture "
                   "reuses the deployed --speculative-config; 'vehicle' only on a handback variant at another Q)")
    if not (isinstance(eng, dict) and eng.get("speculative_config")):
        out.append(f"{pre}: meta.regime.engine has no speculative_config (the deployed --speculative-config a "
                   "vLLM tv capture reuses)")
    return out


def vllm_tv_problems(body, meta, pre="facts/verify.json"):
    """The vLLM rules (DESIGN 2.6) of a task declaring ``meta.vllm_tv`` with ``meta.mt.verify`` (a decode handback
    variant has none and is not checked here). Q = meta.mt.verify.q_per_req (rewritten by a variant), never the
    body's: the LIVE ``spec_method`` folds to the declared ``meta.mt.verify.algorithm``; ``max_decode_query_len ==
    Q``; the speculative-config source (``vllm_source_problems``); ``layer_builders`` non-empty and each layer
    builder entry: ``decode_threshold`` in (None, Q), ``num_speculative_tokens`` in (None, Q - 1),
    ``mtp_decode_qlen`` in (None, Q), ``reorder_batch_threshold`` None or >= Q. ``prefix_builders`` not checked."""
    if not isinstance(body, dict):
        return []
    v = (_mt().mt_of(meta) or {}).get("verify") or {}
    q = v.get("q_per_req")
    out = []
    want = vllm_fold(v.get("algorithm"))
    got = vllm_fold(body.get("spec_method"))
    if not got:
        out.append(f"{pre}: no spec_method (the live vLLM speculative method of the capture)")
    elif got != want:
        out.append(f"{pre}: spec_method {body.get('spec_method')!r} (vLLM {got!r}) != meta.mt.verify.algorithm "
                   f"{v.get('algorithm')!r} (vLLM {want!r})")
    if body.get("max_decode_query_len") != q:
        out.append(f"{pre}: max_decode_query_len {body.get('max_decode_query_len')!r} != meta.mt.verify.q_per_req {q} "
                   "(vLLM's spec-as-decode bound must take the Q-token verify rows as decodes)")
    out += vllm_source_problems(body, meta, pre)
    lb = body.get("layer_builders")
    if not isinstance(lb, dict) or not lb or not all(isinstance(x, list) and x for x in lb.values()):
        out.append(f"{pre}: layer_builders {lb!r} is not a non-empty {{cache key: [builder entry]}} (the layer's "
                   "metadata builders, recorded by the vllm_tv capture)")
        return out
    if q is None:
        return out
    q = int(q)
    for key, ents in sorted(lb.items()):
        for i, e in enumerate(ents):
            if not isinstance(e, dict):
                out.append(f"{pre}: layer_builders[{key!r}][{i}] is not an entry dict")
                continue
            w = f"{pre}: layer_builders[{key!r}][{i}] ({e.get('cls')})"
            if e.get("decode_threshold") not in (None, q):
                out.append(f"{w}: decode_threshold {e['decode_threshold']} not in (None, Q {q})")
            if e.get("num_speculative_tokens") not in (None, q - 1):
                out.append(f"{w}: num_speculative_tokens {e['num_speculative_tokens']} not in (None, Q - 1 = {q - 1})")
            if e.get("mtp_decode_qlen") not in (None, q):
                out.append(f"{w}: mtp_decode_qlen {e['mtp_decode_qlen']} not in (None, Q {q})")
            t = e.get("reorder_batch_threshold")
            if t is not None and (not isinstance(t, int) or isinstance(t, bool) or t < q):
                out.append(f"{w}: reorder_batch_threshold {t!r} < Q {q} (it splits the Q-token verify rows into "
                           "prefills)")
    return out


def verify_body(worker, meta):
    """facts/verify.json of a verify task: the worker's record of the verify batch it built (``fw_sglang_verify
    .verify_facts(runner, q)``: spec_algorithm, spec_input_class, q_per_req, topk, spec_steps, gamma,
    ragged_verify_mode, seq_lens_semantics, seq_lens_cpu_includes_q, backend_self_adds_q, attn_backend, model_type)
    completed with what the task declares: ``num_reqs`` / ``widths`` of the verify grid (``mt_cases.deploy_grid``),
    ``source.serve_flags`` (the deployed flags, when the worker gave none) and ``source.meta_mt_verify`` (exactly
    ``meta.mt.verify``)."""
    M = _mt()
    v = (M.mt_of(meta) or {}).get("verify") or {}
    out = {"schema": SCHEMA, "phase": M.VERIFY, "framework": _fw_name(meta)}
    out.update({k: x for k, x in dict(worker or {}).items() if k not in ("num_reqs", "widths", "source")})
    grid = _verify_grid(meta)
    out["num_reqs"] = sorted({int(e["R"]) for e in grid})
    out["widths"] = sorted({int(e["T"]) for e in grid})
    src = dict((worker or {}).get("source") or {})
    if "serve_flags" not in src:
        src["serve_flags"] = list(((meta or {}).get("regime") or {}).get("serve_flags") or [])
    src["meta_mt_verify"] = v
    out["source"] = src
    return out


def verify_problems(body, meta):
    """Why ``body`` (facts/verify.json) is not the verify batch ``meta.mt.verify`` declares ([] = it is): schema /
    phase / framework, the worker's keys present, Q / topk 1 / ragged mode / algorithm equal to the declaration,
    DSpark-like gamma + 1 == Q, the framework's seq_lens semantics, the grid's num_reqs / widths, and
    ``source.meta_mt_verify`` == meta.mt.verify."""
    M = _mt()
    pre = "facts/verify.json"
    if not isinstance(body, dict):
        return [f"{pre} missing or not json (a task with the target_verify phase: the capture's worker records its "
                "verify batch, fw_sglang_verify.verify_facts)"]
    v = (M.mt_of(meta) or {}).get("verify") or {}
    out = []
    if body.get("schema") != SCHEMA:
        out.append(f"{pre}: schema {body.get('schema')!r} != {SCHEMA!r}")
    if body.get("phase") != M.VERIFY:
        out.append(f"{pre}: phase {body.get('phase')!r} != {M.VERIFY!r}")
    fw = _fw_name(meta)
    if body.get("framework") != fw:
        out.append(f"{pre}: framework {body.get('framework')!r} != the task's {fw!r}")
    for k in VERIFY_WORKER_KEYS + VERIFY_WORKER_KEYS_FW.get(fw, ()):
        if body.get(k) in (None, ""):
            out.append(f"{pre}: no {k}")
    q = v.get("q_per_req")
    if body.get("q_per_req") is not None and body.get("q_per_req") != q:
        out.append(f"{pre}: q_per_req {body.get('q_per_req')} != meta.mt.verify.q_per_req {q}")
    if body.get("draft_token_num") is not None and body.get("draft_token_num") != q:
        out.append(f"{pre}: draft_token_num {body.get('draft_token_num')} != meta.mt.verify.q_per_req {q}")
    if body.get("topk") is not None and (body.get("topk") != M.VERIFY_TOPK or body.get("topk") != v.get("topk")):
        out.append(f"{pre}: topk {body.get('topk')} (chain verify only: topk {M.VERIFY_TOPK}, meta.mt.verify.topk "
                   f"{v.get('topk')})")
    rm = body.get("ragged_verify_mode")
    if rm is not None and (rm not in M.RAGGED_MODES or rm != v.get("ragged", "static")):
        out.append(f"{pre}: ragged_verify_mode {rm!r} (supported {list(M.RAGGED_MODES)}, meta.mt.verify.ragged "
                   f"{v.get('ragged', 'static')!r})")
    algo = str(body.get("spec_algorithm") or "")
    decl = str(v.get("algorithm") or "").upper()
    if decl and algo and algo.upper() != decl and algo.upper() not in SPEC_ALGO_RESOLVES.get(decl, ()):
        out.append(f"{pre}: spec_algorithm {algo!r} != meta.mt.verify.algorithm {v['algorithm']!r}")
    sic = body.get("spec_input_class")
    if sic not in (None, "") and (not isinstance(sic, str) or ":" not in sic):
        out.append(f"{pre}: spec_input_class {sic!r} is not '<module>:<class>'")
    gamma = body.get("gamma")
    if gamma is not None and algo.upper() in GAMMA_ALGORITHMS and q is not None and int(gamma) + 1 != int(q):
        out.append(f"{pre}: gamma {gamma} + 1 != q_per_req {q} ({algo} verifies gamma + 1 tokens per request)")
    sem = body.get("seq_lens_semantics")
    want = SEQ_LENS_SEMANTICS.get(fw)
    if sem is not None and want and sem != want:
        out.append(f"{pre}: seq_lens_semantics {sem!r} != {want!r} ({fw})")
    for k in ("seq_lens_cpu_includes_q", "backend_self_adds_q"):
        if k in body and not isinstance(body[k], bool):
            out.append(f"{pre}: {k} {body[k]!r} is not a boolean")
    try:
        grid = _verify_grid(meta)
    except (M.CaseError, KeyError, TypeError, ValueError) as exc:
        return out + [f"{pre}: meta.mt: {exc}"]
    nr, wd = sorted({int(e["R"]) for e in grid}), sorted({int(e["T"]) for e in grid})
    if body.get("num_reqs") != nr:
        out.append(f"{pre}: num_reqs {body.get('num_reqs')} != the verify grid's {nr}")
    if body.get("widths") != wd:
        out.append(f"{pre}: widths {body.get('widths')} != the verify grid's {wd}")
    if ((body.get("source") or {}).get("meta_mt_verify")) != v:
        out.append(f"{pre}: source.meta_mt_verify != meta.mt.verify (written for another verify declaration)")
    if fw == "vllm" and vllm_tv_declared(meta) and v:
        out += vllm_tv_problems(body, meta, pre)       # vLLM tv1 (2.6); every other task: as before
    return out


def write_verify(task, worker, meta):
    """Complete the worker's record (``verify_body``) and write ``<task>/facts/verify.json``; returns its
    ``verify_problems`` ([] = consistent with meta.mt.verify)."""
    body = verify_body(worker, meta)
    os.makedirs(facts_dir(task), exist_ok=True)
    _write_json(verify_path(task), body)
    return verify_problems(body, meta)


# PORT (MKUT8 T05, not in OLD facts.py): what OLD freeze_layer's capture did after the build for two kinds of task --
# freeze_layer.py:finalize_verify_facts:3873 @044c6464 (SGLang only here: the vLLM target_verify generator writes its
# own facts/verify.json) and _prefix_capture:3036 (sgl_dsv4.env_pin_fact_problems); write_capture_facts calls it.
def capture_finalize(task, meta):  # PORT (MKUT8 T05)
    """``(written fact names, problems)``. An SGLang task with the target_verify phase (``needs_verify``): the rank-0
    worker's verify batch record (``fw_sglang_verify.verify_facts``, written to facts/verify.json by the generator under
    ``MK_PREFIX_FACTS=1``) completed with the task's declaration and checked (``write_verify``; idempotent on a
    completed body). An SGLang DeepSeek-V4 task (``is_sgl_dsv4_meta``): the meta's env pin, ``facts/sgl_dsv4.json``
    (the capture's rank 0, resolved under the pin) and ``facts/sgl_dsv4_env_pin.json`` (the probe) agree
    (``sgl_dsv4.env_pin_fact_problems``; no pin: a problem, every rebind leg would fail closed). Every other task:
    ``([], [])``. ``write_capture_facts`` raises RuntimeError on a problem (OLD: the capture failed)."""
    written, probs = [], []
    if _fw_name(meta) == "sglang" and needs_verify(meta):
        worker = _json(verify_path(task))
        if not isinstance(worker, dict):
            probs.append("facts/verify.json: the capture's rank-0 worker recorded no verify batch "
                         "(fw_sglang_verify.verify_facts under MK_PREFIX_FACTS=1)")
        else:
            probs += write_verify(task, worker, meta)
            written.append(VERIFY_FACT)
    if is_sgl_dsv4_meta(meta):
        D = _sgl_dsv4()
        if D.env_pin_of(meta) is None:
            probs.append(f"meta.{D.META_KEY}.env_pin missing: probe it (hooks/prefix_live_sglang_r1.py resolve-env) and "
                         "re-run layer/tools/deploy_meta.py before the capture")
        else:
            probs += D.env_pin_fact_problems(meta, _json(os.path.join(facts_dir(task), D.FACTS)),
                                             _json(os.path.join(facts_dir(task), D.ENV_PIN_FACT)))
    return written, probs


# ---------------------------------------------------------------------------------------------------------
# check (no torch)
# ---------------------------------------------------------------------------------------------------------

def check(path, meta=None):
    """Problems ([] = complete) of a facts dir (or a task's ``facts/``) for a lite task."""
    d = path if os.path.basename(os.path.normpath(path)) == "facts" else facts_dir(path)
    task = os.path.dirname(d)
    if meta is None:
        meta = _json(os.path.join(task, "meta.json"), {}) or {}
    problems = []
    if not os.path.isdir(d):
        return [f"no facts dir {d}"]
    got = {}
    for name in FACT_FILES:
        v = _json(os.path.join(d, f"{name}.json"))
        if v is None:
            problems.append(f"facts/{name}.json missing or not json")
        got[name] = v or {}
    lay, kv, act, steps, wl = got["layer"], got["kv"], got["act_stats"], got["steps"], got["workload"]
    if lay and not lay.get("boundaries") and lay.get("boundaries") != []:
        problems.append("facts/layer.json: no boundaries list")
    if lay and len(lay.get("arg_roles") or []) != len(lay.get("args") or []):
        problems.append("facts/layer.json: arg_roles does not cover every layer arg")
    for r in lay.get("arg_roles") or []:
        if r not in ROLES:
            problems.append(f"facts/layer.json: unknown arg role {r!r}")
    if kv:
        if not kv.get("caches"):
            problems.append("facts/kv.json: no KV cache recorded")
        for c in kv.get("caches") or []:
            if c.get("status") == "no_cache":
                continue
            for k in ("key", "block_size", "page_shape", "page_dtype", "value_format"):
                if c.get(k) in (None, [], ""):
                    problems.append(f"facts/kv.json: cache {c.get('key')}: no {k}")
            if not str(c.get("value_format") or "").startswith("bytes") and not c.get("value_profile"):
                problems.append(f"facts/kv.json: cache {c.get('key')}: no value_profile to draw the seeded pages at")
    if act:
        roles = lay.get("arg_roles") or []
        by = {a.get("index"): a for a in act.get("args") or []}
        for j, r in enumerate(roles):
            if r == "act" and not (by.get(j) or {}).get("profile"):
                problems.append(f"facts/act_stats.json: act arg {j} has no profile")
        io = meta.get("io") or {}
        for a in io.get("args") or []:
            if a.get("role") == "carried" and (a.get("draw") or {}).get("kind") == "resample" \
                    and not ((act.get("pools") or {}).get(str(a.get("index"))) or {}).get("rows"):
                problems.append(f"facts/act_stats.json: carried arg {a.get('index')} draws by resample but has no pool")
    buckets = [int(b) for b in meta.get("context_buckets") or []]
    if wl:
        have = {int(r["ctx"]) for r in wl.get("runs") or [] if r.get("ctx") is not None}
        miss = [b for b in buckets if b not in have]
        if miss:
            problems.append(f"facts/workload.json: no run at context bucket(s) {miss}")
        if is_mt_meta(meta):
            # MT: a run of every deployed case (by its sig, mt_cases.deploy_grid)
            M = _mt()
            try:
                grid = [e["sig"] for e in M.deploy_grid(meta)]
            except (M.CaseError, KeyError, TypeError, ValueError) as exc:
                grid = []
                problems.append(f"facts/workload.json: meta.mt: {exc}")
            ran = {r.get("sig") for r in wl.get("runs") or []}
            gone = [g for g in grid if g not in ran]
            if gone:
                problems.append(f"facts/workload.json: no run of the MT case(s) {gone} (its runs name no such sig)")
    if steps and not steps.get("steps"):
        problems.append("facts/steps.json: no steps")
    if needs_verify(meta):
        # target_verify: facts/verify.json required and equal to the declaration; every verify step R x Q rows
        problems += verify_problems(_json(os.path.join(d, f"{VERIFY_FACT}.json")), meta)
        q = ((_mt().mt_of(meta) or {}).get("verify") or {}).get("q_per_req")
        for s in (steps or {}).get("steps") or []:
            if s.get("phase") != _mt().VERIFY:
                continue
            r, sq = int(s.get("num_reqs") or 0), int(s.get("q_per_req") or 0)
            if sq != q or int(s.get("tokens") or 0) != r * sq or int(s.get("width") or 0) != r:
                problems.append(f"facts/steps.json: verify step {s.get('index')} ({s.get('case')}): {s.get('width')} "
                                f"requests, num_reqs {r} x q_per_req {sq} != tokens {s.get('tokens')} "
                                f"(meta.mt.verify.q_per_req {q})")
    elif os.path.isfile(os.path.join(d, f"{VERIFY_FACT}.json")) and not vllm_tv_decode_variant(meta):
        # (a vLLM tv decode handback variant keeps the frozen task's verify.json as evidence, 2.12)
        problems.append("facts/verify.json in a task that declares no target_verify phase (meta.mt.phases)")
    if got["index_sets"] and (meta.get("index_sets") or {}) != (got["index_sets"].get("declaration") or {}):
        problems.append("facts/index_sets.json declaration != meta.index_sets")
    man = _json(os.path.join(task, "cases.json"), {}) or {}     # PORT: ut_manifest.json -> cases.json (D-4)
    if man.get("weights_source") == "seeded":
        ws = _json(os.path.join(d, "weight_stats.json"))
        if not ws or not ws.get("ranks"):
            problems.append("facts/weight_stats.json missing: weights_source seeded needs it (facts.py weights)")
        else:
            bad = [f"{k}:{n}" for rec in ws["ranks"].values() for k in ("params", "buffers", "attrs", "deep")
                   for n, x in (rec.get(k) or {}).items() if x.get("policy") == "unsupported"]
            if bad:
                problems.append(f"facts/weight_stats.json: tensors that cannot be seeded {bad[:4]}")
    T = _topk_out()
    if T.declared(meta):
        errs, _ = T.facts_problems(_json(os.path.join(d, f"{T.FACT}.json")), T.declared(meta))
        problems += errs
    fw = ((meta.get("framework") or {}).get("name")) or "vllm"
    if fw == "sglang" and _json(os.path.join(d, "sglang_capture.json")) is None:
        problems.append("facts/sglang_capture.json missing (SGLang task)")
    windex = _json(os.path.join(task, "layer_weights", "rank0.json"), {}) or {}
    if windex and _json(os.path.join(d, "weight_strides.json")) is None:
        no_stride = [n for kind in ("params", "buffers", "attrs", "deep") for n, e in (windex.get(kind) or {}).items()
                     if not (isinstance(e, list) and len(e) >= 3 and isinstance(e[2], list))
                     and not (isinstance(e, dict) and isinstance(e.get("stride"), list))]
        if no_stride:
            problems.append(f"facts/weight_strides.json missing and the weight index has no stride for "
                            f"{len(no_stride)} tensor(s) (e.g. {no_stride[0]})")
    return problems


# ---- PORT: from contract_draft.py @044c6464 (verbatim): the readings migrate() uses ----

def _capture_summary_read(p):
    if isinstance(p, dict):     # an in-memory reference (UT-lite prefix: the live reference, no reference_io .pt)
        d = p
    else:
        try:
            import torch
            d = torch.load(p, map_location="cpu", mmap=True, weights_only=True)
        except Exception:
            return {}
    if not isinstance(d, dict):
        return {}
    out = {"ir_op_priority": (d.get("framework") or {}).get("ir_op_priority")}
    steps = d.get("steps") or []
    if steps:
        ents = _kv_entries((steps[0] or {}).get("extra"))       # one pass, two projections
        # T6c (additive): every KV cache the first step recorded, through layer_capture's normaliser
        # (several caches: extra["kv_caches"]; one cache: the legacy flat record as one entry)
        out["kv_caches"] = _kv_project(ents, KV_CACHE_KEYS)
        # I4 (additive): each cache's captured tensor shape and block-table row stride (the several-cache
        # record has no top-level kv_cache_shape / block_table)
        out["kv_geometry"] = _kv_project(ents, KV_GEOMETRY_KEYS)
        # O2 (additive): the first step's call arguments -- every captured boundary call and the layer call --
        # as descriptions (tensor: {shape, dtype}; scalars as recorded): the deployed call's constants
        # (eps, multipliers, iteration counts) and the port <-> argument layout a runnable draft is built on
        out["boundary_args"] = _call_args_summary(steps[0])
    for s in steps:
        ex = s.get("extra") or {}
        if not ex.get("kv_cache_shape"):
            continue
        bt = ex.get("block_table")
        out.update(kv_cache_shape=[int(x) for x in ex["kv_cache_shape"]],
                   kv_block_dim=int(ex.get("kv_block_dim", 0)),
                   block_size=int(ex["block_size"]) if ex.get("block_size") else None,
                   block_table_stride=int(bt.stride(0)) if hasattr(bt, "stride") and bt.dim() == 2 else None)
        break
    return out


def _arg_desc(x):
    """A captured call argument as JSON: {shape, dtype} for a tensor, the value of a scalar / None / str,
    a list for a list / tuple, a dict for a dict, else the type name."""
    try:
        import torch
        if torch.is_tensor(x):
            return {"shape": [int(d) for d in x.shape], "dtype": str(x.dtype).replace("torch.", "")}
    except Exception:  # noqa: BLE001
        pass
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if isinstance(x, (list, tuple)):
        return [_arg_desc(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _arg_desc(v) for k, v in x.items()}
    return type(x).__name__


def _call_args_summary(step):
    """{"layer": {args, kwargs, out}, "boundaries": {name: [{args, kwargs, out} per call]}} of one captured
    step, described by :func:`_arg_desc`."""
    def one(c):
        c = c if isinstance(c, dict) else {}
        return {"args": [_arg_desc(a) for a in c.get("args") or []],
                "kwargs": {str(k): _arg_desc(v) for k, v in (c.get("kwargs") or {}).items()},
                "out": _arg_desc(c.get("out"))}
    step = step if isinstance(step, dict) else {}
    return {"layer": one(step),
            "boundaries": {str(n): [one(c) for c in calls or []]
                           for n, calls in (step.get("boundaries") or {}).items() if isinstance(calls, list)}}


# The two projections of a captured cache record. Their key ORDER is part of the output: ``kv_caches`` is written
# verbatim (repr) into ref_stages.py's KV_CACHES and the goldens.
KV_CACHE_KEYS = ("key", "path", "block_size", "tokens_per_entry", "window", "dtype", "record_fmt", "page_shape")
KV_GEOMETRY_KEYS = ("key", "path", "kv_cache_shape", "kv_block_dim", "block_size", "block_table_stride", "dtype")


def _kv_entries(extra):
    """Every KV cache a captured step recorded (``layer_capture.kv_entries``: the several-cache and the legacy
    format), one full record each -- the union of the ``kv_caches`` and ``kv_geometry`` fields, read once with one
    rule per field. dtype: the cache tensor's, else the spec's (a cache without an allocated tensor). None when the
    capture module is not importable here (no cache facts)."""
    try:
        LC = _lc()      # PORT: layer_capture from this hooks/ dir
    except Exception:
        return None
    out = []
    for e in LC.kv_entries(extra):
        if not isinstance(e, dict):
            continue
        spec = e.get("spec") if isinstance(e.get("spec"), dict) else {}
        shape = e.get("kv_cache_shape")
        bt = e.get("block_table")
        out.append({
            "key": e.get("key"), "path": e.get("path"),
            "block_size": int(e["block_size"]) if e.get("block_size") else None,
            "tokens_per_entry": int(e["tokens_per_entry"]) if e.get("tokens_per_entry") else None,
            "window": e.get("window"),
            "dtype": str(e.get("kv_cache_dtype") or spec.get("dtype") or "").replace("torch.", "") or None,
            # the record format the backend names (e.g. a packed latent record), when the spec says
            "record_fmt": spec.get("cache_dtype_str"),
            "page_shape": [int(x) for x in shape[1:]] if isinstance(shape, (list, tuple)) and len(shape) > 1 else None,
            "kv_cache_shape": [int(x) for x in shape] if isinstance(shape, (list, tuple)) else None,
            "kv_block_dim": int(e.get("kv_block_dim", 0) or 0),
            "block_table_stride": int(bt.stride(0)) if hasattr(bt, "stride") and bt.dim() == 2 else None,
        })
    return out


def _kv_project(entries, keys):
    """``entries`` (``_kv_entries``) cut to ``keys``, in that order; None stays None."""
    return None if entries is None else [{k: r[k] for k in keys} for r in entries]


def _sglang_capture(task, pt=None):
    """What an SGLang capture (layer_capture_sglang) recorded beyond tensors: the residual-stream
    descriptors of the first step, the layer flags and the first step's KV extra. {} when absent."""
    if pt is None:
        fs = _facts_json(task, "sglang_capture")  # UT-lite: the json fields of the same reading
        if isinstance(fs, dict):
            return deepcopy(fs)
    if isinstance(pt, dict):    # an in-memory reference (UT-lite prefix: the live reference, no reference_io .pt)
        d = pt
    else:
        p = pt or os.path.join(task, "reference_io", "rank0.pt")
        if not os.path.isfile(p):
            return {}
        try:
            import torch
            d = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
        except Exception:
            return {}
    steps = d.get("steps") or []
    s0 = steps[0] if steps else {}
    ex = {k: v for k, v in (s0.get("extra") or {}).items() if k != "kv_window"}
    return {"stream_in": s0.get("stream_in") or {}, "stream_out": s0.get("stream_out") or {},
            "layer_flags": (d.get("framework") or {}).get("layer_flags") or {}, "extra": ex}


def _facts_json(task, name):
    """PORT: contract_draft._facts_json @044c6464 (``_sglang_capture`` without an in-memory reference)."""
    if not task:
        return None
    p = os.path.join(task, "facts", f"{name}.json")
    if not os.path.isfile(p):
        return None
    try:
        with open(p) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def deepcopy(x):     # PORT: contract_draft's ``from copy import deepcopy``
    import copy
    return copy.deepcopy(x)


# ---------------------------------------------------------------------------------------------------------
# PORT (new, MKUT8 skill gap): the capture's facts writer (OLD ``freeze_layer capture`` -> ``lite_convert`` ->
# ``migrate``). ``mkut.py run --step capture`` runs ``mk_ut/synth_ref.py build``: every rank's ``setup`` in generation
# mode; a shim calls ``capture_writes_facts`` before and ``write_capture_facts`` after its harness setup.
# ---------------------------------------------------------------------------------------------------------
FACTS_ENV = "MK_PREFIX_FACTS"        # prefix_live(_sglang).generate_for: layer_weights/ + facts/prefix_rank*.json
WRITE_ENV = "MK_FACTS_WRITE"         # "0": never write facts here (the agent writes them itself); "1": rewrite
#                                      pinned facts though the generator is unchanged (_pinned_facts_reason)
WAIT_ENV = "MK_FACTS_WAIT_S"         # rank 0 waits this long for every rank's live reference (default 1800 s)
PREFIX_TOPK_FACT = "prefix_topk"     # facts/prefix_topk.json (family decoder_attn_indexer_2pool, GLM-I11)
STATE_LAYOUT_RECORD = "state_layout.rank0.json"     # <cache dir>/: a hook's record of a state cache's in-page layout
KV_FORMAT_RECORD = "kv_format.rank0.json"     # PORT (MKUT8 T03): <cache dir>/: the harness's own kv_format()


def capture_skip_reason(task):
    """Why this process must NOT write the task's facts / layer_weights (None = it is the capture). Generation mode
    also runs in the cold verify's regenerations (locked, pinned facts), the judge's two-generation repro and the
    preflight's reduced copy (both into another cache dir): none of them may rewrite pinned facts (MKUT8 T07)."""
    task = os.path.abspath(task)
    if os.environ.get("MK_UT_LITE_GENERATE") != "1":
        return "not generation mode"
    if os.environ.get("MK_COLD_VERIFY") == "1":
        return "cold verify regeneration (MK_COLD_VERIFY=1)"
    if os.environ.get("MK_UT_LITE_CACHE_DIR"):
        return "a regeneration into another cache dir (repro / preflight)"
    if os.path.exists(os.path.join(task, "verdict", "ut.inputs.json")):
        return "the task is locked (verdict/ut.inputs.json)"
    if os.environ.get(WRITE_ENV) == "0":
        return f"{WRITE_ENV}=0"
    if not os.access(os.path.join(task, "facts"), os.W_OK):
        return "facts/ is not writable"
    return _pinned_facts_reason(task)


GENERATOR_PINS = ("layer_hooks.py", "hooks", "cases.json")      # what the capture's facts are a function of (pinned)


def _pinned_facts_reason(task):
    """After ``run --step generate`` pinned facts/ (``meta.integrity["facts"]``) a generation that did not change the
    generator (``GENERATOR_PINS`` still equal to their pins) is a lazy reference rebuild -- smoke / controls /
    ``synth_ref ensure`` on a task whose ``cache/`` was deleted or not copied (MKE2E T05) -- and must not rewrite the
    pinned facts / layer_weights (static then fails "integrity: facts"). A changed generator is a re-capture (writes);
    a deliberate re-capture of an unchanged generator: ``MK_FACTS_WRITE=1``. None = may write."""
    pins = (_json(os.path.join(task, "meta.json"), {}) or {}).get("integrity")
    if not isinstance(pins, dict) or "facts" not in pins or os.environ.get(WRITE_ENV) == "1":
        return None
    gen = [r for r in GENERATOR_PINS if r in pins]
    try:
        integ = _synth_ref(task)._integrity()
        if any(integ.sha256_path(os.path.join(task, r)) != pins[r] for r in gen):
            return None
    except Exception:  # noqa: BLE001 -- cannot tell: keep the pinned facts
        pass
    return (f"facts/ pinned by `run --step generate` and the generator ({', '.join(gen)}) unchanged: a lazy "
            f"reference rebuild keeps the pinned facts (a deliberate re-capture: {WRITE_ENV}=1 run --from capture)")


def capture_writes_facts(task):
    """Call at the top of the shim's ``setup``: True in the capture (then ``MK_PREFIX_FACTS=1`` is set so the
    prefix generator writes ``layer_weights/rank*.json`` + ``ctor.json`` + ``facts/prefix_rank*.json``, which
    ``plan_controls`` / ``router_spec`` read); False elsewhere (the env is left as it is)."""
    why = capture_skip_reason(task)
    if why is None:
        os.environ[FACTS_ENV] = "1"
    return why is None


def _synth_ref(task):
    import importlib.util
    key = "_facts_synth_ref_" + hashlib.sha256(os.path.abspath(task).encode()).hexdigest()[:12]
    m = sys.modules.get(key)
    if m is None:
        spec = importlib.util.spec_from_file_location(key, os.path.join(task, "mk_ut", "synth_ref.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        sys.modules[key] = m
    return m


def prefix_topk_fact(task, meta, refs):
    """facts/prefix_topk.json of a task that declares ``meta.prefix_topk`` (GLM-I11): the stamp every rank's live
    reference carries (``ref["mk_prefix_topk"]``, written by the shim's prefix top-k guard), checked against the
    declaration and the cases.json stamp (MKUT8 T11 tools/prefix_topk_fact.py). None when not declared."""
    decl = (meta or {}).get("prefix_topk")
    if not decl:
        return None
    man = _json(os.path.join(task, "cases.json"), {}) or {}
    src = (((man.get("generator") or {}).get("prefix_topk")) or {}).get("src_sha256")
    ranks = {}
    for r, ref in enumerate(refs):
        st = (ref or {}).get("mk_prefix_topk")
        if not st:
            raise RuntimeError(f"prefix_topk: rank {r}'s live reference has no mk_prefix_topk stamp (meta.prefix_topk "
                               "is declared: the shim's prefix top-k guard did not run)")
        if {"rule": st.get("rule"), "version": st.get("version")} != decl:
            raise RuntimeError(f"prefix_topk: rank {r} stamp {st.get('rule')}/{st.get('version')} != meta {decl}")
        if src is not None and st.get("src_sha256") != src:
            raise RuntimeError(f"prefix_topk: rank {r} stamp src {st.get('src_sha256')} != cases.json {src}")
        ranks[str(r)] = {"index_topk": st.get("index_topk"), "owners": st.get("owners"),
                         "layers": {str(k): v for k, v in (st.get("layers") or {}).items()}}
    return {"schema": SCHEMA, "declaration": decl, "src_sha256": src, "ranks": ranks,
            "source": "ref['mk_prefix_topk'] of every rank's live reference (the shim's prefix top-k guard, GLM-I11)"}


MOE_TOPK_FACT = "moe_topk"           # PORT (MKCA4-T16): facts/moe_topk.json
MOE_TOPK_SCHEMA = "mk.moe_topk_fact/1"
MOE_TOPK_ENV = "MK_SORTED_MOE_TOPK"


def moe_topk_fact(meta, refs):
    """PORT (MKCA4-T16): facts/moe_topk.json of a task frozen with the sorted MoE top-k (``meta.regime.env``
    MK_SORTED_MOE_TOPK not in ("", "0")): every rank's ``ref["mk_moe_topk"]`` stamp (prefix_live.moe_topk_watch: the
    patch installed and counting, the target layer's calls, the reads of the patched flag inside them, its fused_moe
    modules), null for a rank without one. prepare_direct leaves ``moe_topk_order`` out of mk_guard.json, and the
    hand-back gate accepts that, only when every rank proves no read over >= 1 call (handback_lib.moe_topk_proof).
    None when the regime does not sort."""
    env = ((meta or {}).get("regime") or {}).get("env") or {}
    v = str(env.get(MOE_TOPK_ENV) or "") if isinstance(env, dict) else ""
    if v in ("", "0"):
        return None
    ranks = {}
    for r, ref in enumerate(refs):
        st = ref.get("mk_moe_topk") if isinstance(ref, dict) else None
        ranks[str(r)] = json.loads(json.dumps(st)) if isinstance(st, dict) else None
    return {"schema": MOE_TOPK_SCHEMA, "env": f"{MOE_TOPK_ENV}={v}", "ranks": ranks,
            "source": "ref['mk_moe_topk'] of every rank's live reference (prefix_live.moe_topk_watch over the target "
                      "layer's calls in the capture; cases_vllm.sorted_moe_topk counts the patched flag's reads)"}


def merge_state_layout(kv, rec):
    """``kv`` (facts/kv.json) with a hook's state-layout record (``{"states": [...], "path"?, "raw"?}``, MKUT8 T16
    ``layer_hooks._record_state_layout``) put on its cache: the one whose key / path ends with ``rec["path"]``, else
    the only live cache. A cache that already has ``state_layout`` (the capture recorded it) is kept."""
    if not isinstance(rec, dict) or not rec.get("states"):
        return kv
    live = [c for c in kv.get("caches") or [] if isinstance(c, dict) and c.get("status") != "no_cache"]
    want = rec.get("path")
    hit = [c for c in live if want and (str(c.get("key", "")).endswith(want) or str(c.get("path", "")).endswith(want))]
    c = hit[0] if hit else (live[0] if len(live) == 1 else None)
    if c is None:
        raise RuntimeError(f"state_layout record for {want!r}: no single facts/kv.json cache to put it on")
    if not isinstance(c.get("state_layout"), list):
        c["state_layout"] = rec["states"]
        c["state_layout_source"] = "hook record " + STATE_LAYOUT_RECORD + json.dumps({"raw": rec.get("raw")})
    return kv


# PORT (MKUT8 T03): the KV value format the harness judges a cache's write in (its ``kv_format()``: the live KV spec,
# ``cases_vllm.cache_kv_format``) recorded by the shim in generation mode, merged into facts/kv.json. The capture's
# record may carry no spec (vLLM DeepSeek-V4 SWA ring: spec None, uint8 page [64, 584]); ``value_format`` then falls
# back to the regime's ``kv_cache_dtype`` ("fp8" -> a plain fp8 code), while the harness reads the live spec: "fp8" is
# an alias of the packed record ``fp8_ds_mla`` there (fp8 nope codes + scales + bf16 rope per token), judged as bytes
# (D-17 refused the mismatch at the controls step). Only a spec-less capture record is replaced, and only by a packed
# (``bytes:``) format (byte-exact: stricter); any other disagreement is an error.
def _kv_rel(n):  # PORT (MKUT8 T03): == ut_gates._kv_fact_of's layer-relative name
    import re
    m = re.search(r"(?:^|\.)layers\.\d+\.(.*)$", str(n))
    return m.group(1) if m else str(n)


def merge_kv_format(kv, rec):  # PORT (MKUT8 T03)
    """``kv`` (facts/kv.json) with the harness's kv_format record (``{"kv_format": str | {cache name: format}}``,
    written by the shim's ``_record_kv_format``) applied: a cache whose capture record has no spec and whose
    ``value_format`` is not what the harness judges gets the harness's packed ``bytes:`` format (the capture's value
    kept as ``value_format_capture``); RuntimeError when the harness reports a plain format that differs, or a
    name that matches no single live cache."""
    fmt = (rec or {}).get("kv_format")
    if not fmt:
        return kv
    live = [c for c in kv.get("caches") or [] if isinstance(c, dict) and c.get("status") != "no_cache"]
    pairs = list(fmt.items()) if isinstance(fmt, dict) else [(None, fmt)]
    for name, j in pairs:
        if name is None:
            hits = live if len(live) == 1 else []
        else:
            hits = [c for c in live if name in (c.get("key"), c.get("path"))] or \
                [c for c in live if _kv_rel(c.get("key")) == _kv_rel(name) or _kv_rel(c.get("path")) == _kv_rel(name)]
        if len(hits) != 1:
            raise RuntimeError(f"kv_format record {name!r}: no single facts/kv.json cache ({len(hits)} match)")
        c, j = hits[0], str(j)
        if c.get("value_format") == j:
            continue
        if c.get("spec") is None and j.startswith("bytes:"):
            c["value_format_capture"] = c.get("value_format")
            c["value_format"] = j
            c.pop("value_profile", None)
            c["value_format_source"] = ("the harness's kv_format() of the live KV spec (" + KV_FORMAT_RECORD +
                                        "): the capture record has no spec")
            continue
        raise RuntimeError(f"kv_format of cache {c.get('key')}: the harness judges {j!r}, the capture recorded "
                           f"{c.get('value_format')!r} (spec {'present' if c.get('spec') is not None else 'absent'})")
    return kv


# PORT (MKUT8 T03 / T07): the facts OLD wrote at the END of generate (``freeze_layer.lite_convert`` -> ``migrate``,
# after ``meta.io`` / ``meta.compare.topk_out`` existed). The capture writes facts before generate, so
# ``layer/examples/tools/generate_meta.py`` calls this after it wrote the generate-time meta.
def generate_facts(task, refs, meta=None):  # PORT (MKUT8 T03 / T07)
    """Rewrite ``act_stats.json`` (its ``pools`` hold rows of meta.io's resample-drawn carried args) and
    ``topk_out.json`` (its ``declaration`` is meta.compare.topk_out) exactly as ``migrate`` writes them from ``refs``
    (every rank's live reference) under the current meta. Returns the rewritten names."""
    task = os.path.abspath(task)
    meta = meta if meta is not None else (_json(os.path.join(task, "meta.json"), {}) or {})
    out = facts_dir(task)
    ref0 = refs[0]
    written = []
    if any(a.get("role") == "carried" and (a.get("draw") or {}).get("kind") == "resample"
           for a in (meta.get("io") or {}).get("args") or []):
        roles = arg_roles(ref0["steps"], ref0.get("call_names"))
        buckets = [int(b) for b in meta.get("context_buckets") or []]
        _write_json(os.path.join(out, "act_stats.json"), act_facts(refs, meta, roles, buckets))
        written.append("act_stats")
    T = _topk_out()
    if T is not None and T.ref_own(ref0.get("steps") or []):
        r1 = _r1_facts(meta, task)
        fct = (r1.topk_facts_of_refs(refs, T.declared(meta)) if r1 is not None
               else T.facts_of_refs(refs, T.declared(meta)))
        _write_json(os.path.join(out, f"{T.FACT}.json"), fct)
        written.append(T.FACT)
    return written


def write_capture_facts(task, rank, world, timeout=None):
    """The capture's facts, from rank 0 after every rank saved its live reference (OLD ``migrate``): facts/
    capture_summary, layer, framework, kv, index_sets, act_stats, steps, workload (+ sglang_capture, topk_out by
    framework / layer), prefix_topk.json (``meta.prefix_topk``) and a hook's state-layout record. Keeps an existing
    ``capture_summary.json["preflight"]`` (P1). Never ``reference_io/`` (U-L4), never outside a capture
    (``capture_skip_reason``). Returns the written names (None when skipped / not rank 0)."""
    import time
    task = os.path.abspath(task)
    why = capture_skip_reason(task)
    if why is not None or int(rank) != 0:
        if why is not None and int(rank) == 0 and why != "not generation mode":
            print(f"[facts_writer] facts not written: {why}", flush=True)
        return None
    sr = _synth_ref(task)
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    limit = float(timeout or os.environ.get(WAIT_ENV) or 1800)
    t0 = time.time()
    while True:
        refs = [sr.cached(task, meta, r) for r in range(int(world))]
        if all(r is not None for r in refs):
            break
        if time.time() - t0 > limit:
            raise RuntimeError(f"facts_writer: a rank's live reference is missing after {limit:.0f} s "
                               f"({[r is not None for r in refs]})")
        time.sleep(2.0)
    fdir = facts_dir(task)
    pre = (_json(os.path.join(fdir, "capture_summary.json"), {}) or {}).get("preflight")
    res = migrate(task, refs=refs)
    if pre is not None:
        cs = _json(os.path.join(fdir, "capture_summary.json"), {}) or {}
        cs["preflight"] = pre
        _write_json(os.path.join(fdir, "capture_summary.json"), cs)
    ptk = prefix_topk_fact(task, meta, refs)
    if ptk is not None:
        _write_json(os.path.join(fdir, f"{PREFIX_TOPK_FACT}.json"), ptk)
        res["written"] = sorted(set(res["written"]) | {PREFIX_TOPK_FACT})
    mtk = moe_topk_fact(meta, refs)       # PORT (MKCA4-T16): the sorted-top-k patch's reads in the target layer
    if mtk is not None:
        _write_json(os.path.join(fdir, f"{MOE_TOPK_FACT}.json"), mtk)
        res["written"] = sorted(set(res["written"]) | {MOE_TOPK_FACT})
    fin, probs = capture_finalize(task, meta)     # PORT (MKUT8 T05): SGLang verify.json + the DSv4 env pin check
    res["written"] = sorted(set(res["written"]) | set(fin))
    if probs:
        raise RuntimeError(f"facts_writer: capture facts refused: {probs}")
    rec = _json(os.path.join(sr.cache_dir(task), STATE_LAYOUT_RECORD))
    if rec:
        _write_json(os.path.join(fdir, "kv.json"), merge_state_layout(_json(os.path.join(fdir, "kv.json")), rec))
    kfr = _json(os.path.join(sr.cache_dir(task), KV_FORMAT_RECORD))     # PORT (MKUT8 T03): the harness's kv_format
    if kfr:
        _write_json(os.path.join(fdir, "kv.json"), merge_kv_format(_json(os.path.join(fdir, "kv.json")), kfr))
    print(f"[facts_writer] rank 0 wrote facts {res['written']} from {len(refs)} rank reference(s)", flush=True)
    return res["written"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("weights")
    w.add_argument("task")
    w.add_argument("--out")
    c = sub.add_parser("check")
    c.add_argument("path")
    s = sub.add_parser("show")
    s.add_argument("task")
    s.add_argument("name", nargs="?", default="layer")
    a = ap.parse_args(argv)
    if a.cmd == "weights":
        ws = weight_stats(a.task)
        out = a.out or os.path.join(facts_dir(a.task), "weight_stats.json")
        _write_json(out, ws)
        bad = [f"{r}:{k}:{n}" for r, rec in ws["ranks"].items() for k in ("params", "buffers", "attrs", "deep")
               for n, x in (rec.get(k) or {}).items() if x.get("policy") == "unsupported"]
        print(json.dumps({"ok": not bad, "out": out, "unsupported": bad[:20]}))
        print(f"FACTS_WEIGHTS: {'PASS' if not bad else 'FAIL'} out={out}")
        return 0 if not bad else 1
    if a.cmd == "check":
        p = check(a.path)
        print(json.dumps({"ok": not p, "problems": p}, indent=1))
        print(f"FACTS_CHECK: {'PASS' if not p else 'FAIL'} ({len(p)} problems)")
        return 0 if not p else 1
    print(json.dumps(read(a.task, a.name), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
