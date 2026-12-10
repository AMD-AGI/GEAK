"""Deployment facts of a layer task, as json only (UT-lite, docs/ut_lite_design.md §6).

A UT-lite task keeps no tensor file. What its consumers need besides tensors
-- the reference's KV geometry, the IR op priorities, the first step's call arguments, the index-set
declaration, the activation scales a seeded input is drawn at -- lives in ``<task>/facts/*.json``:

  capture_summary.json  exactly ``contract_draft._capture_summary_read`` of the rank-0 live reference (IR priorities,
                        per-cache summary + geometry, the first step's boundary / layer call descriptions, the
                        legacy flat KV keys): what contract_draft reads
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
  workload.json         contexts, widths, steps per (ctx, width) run, observed weighting if any
  topk_out.json         (U3) a layer that returns its own top-k: ``topk_out.facts_of_refs`` -- the declaration
                        (meta.compare.topk_out), per step shape / valid counts, every rank's reference problems
  weight_stats.json     (``facts.py weights``; ``weights_source: seeded``) per rank, every loaded weight tensor:
                        its values (small), per-slice mean / std (float) or value histogram (bytes, codes, ids)

Subcommands::

  facts.py check <task|facts dir>          the facts a lite task needs are present and well formed
  facts.py show <task> [name]              print one facts file

Nothing here pins anything; ``task_scaffold pin`` hashes ``facts/`` as a directory for a lite task.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = "mk.facts/1"
FACT_FILES = ("capture_summary", "layer", "framework", "kv", "index_sets", "act_stats", "steps", "workload")
OPTIONAL_FILES = ("weight_strides", "sglang_capture", "weight_stats", "topk_out")
ROLES = ("positions", "ids", "act", "none", "other")
SIG_DIGITS = 6


# ---------------------------------------------------------------------------------------------------------
# json helpers (no torch)
# ---------------------------------------------------------------------------------------------------------

def _topk_out():
    import importlib.util
    m = sys.modules.get("_facts_topk_out")
    if m is None:
        spec = importlib.util.spec_from_file_location("_facts_topk_out", os.path.join(HERE, "topk_out.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules["_facts_topk_out"] = m
        spec.loader.exec_module(m)
    return m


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


def steps_facts(ref, buckets):
    out = []
    for i, s in enumerate(ref["steps"]):
        sl = step_seq_lens(s.get("extra"))
        out.append({"index": i, "seq_lens": sl, "width": len(sl), "bucket": nearest_bucket(sl[0], buckets) if sl else None,
                    "boundary_calls": {n: len(c or []) for n, c in (s.get("boundaries") or {}).items()}})
    return {"schema": SCHEMA, "n_steps": len(out), "steps": out}


def runs_of(steps):
    """[(bucket, width, n consecutive steps)] of a captured step list (one decode request per run)."""
    runs = []
    for s in steps:
        key = (s["bucket"], s["width"])
        if runs and runs[-1][0] == key and s["seq_lens"] and runs[-1][2] and \
                [x + 1 for x in runs[-1][2]] == s["seq_lens"]:
            runs[-1][1] += 1
            runs[-1][2] = s["seq_lens"]
            continue
        runs.append([key, 1, s["seq_lens"]])
    return [(k[0], k[1], n) for k, n, _ in runs]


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
    import contract_draft as CD
    meta = _json(os.path.join(task, "meta.json"), {}) or {}
    tp = int(meta.get("tp") or 1)
    ranks = list(range(tp)) if ranks is None else ranks
    if not refs:
        raise ValueError(f"{task}: migrate needs the live references (refs)")
    written = {}
    # 1. the exact contract_draft readings
    cap = CD._capture_summary_read(refs[0])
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
    st = steps_facts(ref0, buckets)
    _write_json(os.path.join(out, "steps.json"), st)
    spec = _json(os.path.join(task, "freeze_spec.json"), {}) or {}
    runs = runs_of(st["steps"])
    _write_json(os.path.join(out, "workload.json"), {
        "schema": SCHEMA, "contexts": buckets, "widths": [int(w) for w in meta.get("widths") or [1]],
        "runs": [{"ctx": b, "width": w, "steps": n} for b, w, n in runs],
        "capture_steps": spec.get("steps"), "workload": meta.get("workload"),
        "weighting": "observed" if meta.get("workload") else "uniform"})
    written.update({k: True for k in ("layer", "framework", "kv", "index_sets", "act_stats", "steps", "workload")})
    T = _topk_out()
    if T.ref_own(ref0.get("steps") or []):
        # U3: the layer's own returned top-k (only such a task gets the file: every other task's facts unchanged)
        _write_json(os.path.join(out, f"{T.FACT}.json"), T.facts_of_refs(refs, T.declared(meta)))
        written[T.FACT] = True
    return {"ok": True, "out": out, "written": sorted(written), "ranks": ranks}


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
    if steps and not steps.get("steps"):
        problems.append("facts/steps.json: no steps")
    if got["index_sets"] and (meta.get("index_sets") or {}) != (got["index_sets"].get("declaration") or {}):
        problems.append("facts/index_sets.json declaration != meta.index_sets")
    man = _json(os.path.join(task, "ut_manifest.json"), {}) or {}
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
