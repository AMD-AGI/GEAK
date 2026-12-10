#!/usr/bin/env python3
"""Freeze PHASE=plan, the mechanical part: device and framework identity, the run dir, a draft of
the layer kinds, and the deployed regime parsed once for every kind.

    freeze_plan.py --model M --exp-root R --tp 4 --gpu-lock GPU_LOCK --gpu-pool 4 \
        [--framework vllm|sglang] [--framework-src S] [--image-digest D] [--expected-gfx gfx942] \
        [--env K=V ...] -- <deployed serve flags>

    freeze_plan.py from-kf <info-pack dir> --gpu-lock GPU_LOCK --gpu-pool 4 --tp-groups 4+5 [--model M] \
        [--variant V] [--kind K] [--index N] [--out freeze_spec.json] [--steps 8] [--tol 0.02] \
        [--deterministic] [--env K=V] [--drop-env K] [--drop-flag FLAG] [--serve-flag FLAG[=V]] \
        [--widths 1,2] [--contexts 1024] [--no-preflight] ...

``from-kf`` (a KF L4 info pack instead of the plan, see ``from_kf``) writes the ``freeze_spec.json`` that
``freeze_layer.py init --ut-mode lite`` writes, plus the pack's own facts under ``kf``. The pack's regime is the
deployment regime (``deploy_regime`` / ``kf.deploy_regime``); the freeze regime is it with the pack's
``regime.freeze_overrides``, ``--deterministic`` and the explicit overrides applied in that order (A3,
freeze_regime.py); with none of them it is the pack's regime unchanged.

Writes ``<eval_dir>/plan_draft.json`` and prints it:
  eval_dir, device {gfx, target, marketing_name, physical_cu_count}, framework {name, commit,
  src_commit, image_digest, version}, deploy {serve_flags, env, engine, unknown_flags},
  layer_class (the decoder layer ``module:Class`` when the model module defines exactly one,
  else ``layer_class_candidates``), draft_kinds [{draft_name, layer_indices, representative_index,
  signature}].

A draft kind groups the layers whose per-layer config values are all equal (every per-layer list of
the config and its text / language sub-config -- length num_hidden_layers, or that plus the
appended MTP layers --, plus ``first_k_dense_replace``, ``num_<x>_layers`` first-K counts,
``mlp_only_layers``, ``moe_layer_freq`` and ``decoder_sparse_step``). That is what the config says, not what the forward
does: the plan agent checks it against the model source (a code path the config does not show, a
per-layer special case), names the kinds and writes ``layer_spec.json``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_regime():
    """scripts/freeze_regime.py (stdlib only; sys.path untouched), shared through sys.modules with freeze_layer."""
    if "freeze_regime" not in sys.modules:
        import importlib.util
        spec = importlib.util.spec_from_file_location("freeze_regime", os.path.join(HERE, "freeze_regime.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["freeze_regime"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["freeze_regime"]


FR = _load_regime()

_SUBKEYS = ("text_config", "language_config", "llm_config")


def _configs(cfg):
    return [cfg] + [cfg[s] for s in _SUBKEYS if isinstance(cfg.get(s), dict)]


# Integer config fields that are not "the first K layers differ" counts.
_NOT_FIRST_K = {"num_hidden_layers", "num_nextn_predict_layers", "num_mtp_layers"}
_FIRST_K_RE = re.compile(r"^num_\w+_layers$")


def per_layer(v, d, n):
    """``v[:n]`` when ``v`` is a per-decoder-layer list of the config dict ``d``: length n, or n plus
    the MTP layers appended after the decoder layers (``num_nextn_predict_layers``, e.g. a
    ``compress_ratios`` with one entry per layer and one for the MTP layer); else None."""
    if not isinstance(v, list):
        return None
    extra = d.get("num_nextn_predict_layers")
    if len(v) == n or (isinstance(extra, int) and extra > 0 and len(v) == n + extra):
        return v[:n]
    return None


def layer_signatures(cfg):
    """Per layer, the config values that differ between layers: {name: value}."""
    n = next((d["num_hidden_layers"] for d in _configs(cfg) if isinstance(d.get("num_hidden_layers"), int)), None)
    if not n:
        raise ValueError("config has no num_hidden_layers")
    sigs = [{} for _ in range(n)]
    for d in _configs(cfg):
        for key, v in d.items():
            v = per_layer(v, d, n)
            if v is not None:
                vals = [json.dumps(x, sort_keys=True) for x in v]
                if 1 < len(set(vals)) < n:
                    for i in range(n):
                        sigs[i][key] = v[i]
        k = d.get("first_k_dense_replace")
        if isinstance(k, int) and 0 < k < n:
            for i in range(n):
                sigs[i]["first_k_dense_replace"] = "dense" if i < k else "moe"
        # "num_<x>_layers": the first K layers run another variant (DeepSeek-V4 num_hash_layers:
        # hash routing in layers 0..K-1), like first_k_dense_replace.
        for key, k in d.items():
            if (_FIRST_K_RE.match(key) and key not in _NOT_FIRST_K and isinstance(k, int)
                    and not isinstance(k, bool) and 0 < k < n):
                for i in range(n):
                    sigs[i][key] = i < k
        mlp_only = d.get("mlp_only_layers")
        if isinstance(mlp_only, list) and mlp_only:
            for i in range(n):
                sigs[i]["mlp_only_layers"] = i in mlp_only
        # DeepSeek: MoE where layer % moe_layer_freq == 0; Qwen-MoE: where (layer + 1) % step == 0.
        for key, off in (("moe_layer_freq", 0), ("decoder_sparse_step", 1)):
            f = d.get(key)
            if isinstance(f, int) and f > 1:
                for i in range(n):
                    sigs[i][key] = (i + off) % f == 0
    return sigs


def representative(idxs):
    """The layer a kind is frozen at: its smallest index, except layer 0 when the kind has another.
    The model calls its first decoder layer with ``residual=None`` (no residual stream yet), so layer
    0 runs another branch of the forward (no residual add in the input norm) than every later layer
    of its kind; an oracle captured there never tests the path the other layers run. Layer 0 alone
    (a kind of its own) stays layer 0."""
    later = [i for i in idxs if i > 0]
    return min(later) if later else min(idxs)


def draft_kinds(cfg):
    groups = {}
    for i, sig in enumerate(layer_signatures(cfg)):
        groups.setdefault(json.dumps(sig, sort_keys=True), []).append(i)
    kinds = []
    for j, (sig, idxs) in enumerate(sorted(groups.items(), key=lambda kv: kv[1][0])):
        kinds.append({"draft_name": f"kind{j}", "layer_indices": idxs, "representative_index": representative(idxs),
                      "signature": json.loads(sig)})
    return kinds


# vLLM internals read by layer_class / deploy (format: framework_reads.py; resolved in the installed vLLM by tests/test_vllm_reads.py).
VLLM_READS = {
    "vllm.model_executor.models.registry": ["_VLLM_MODELS"],
    "vllm.engine.arg_utils": ["EngineArgs", "EngineArgs.add_cli_args"],
    "vllm.utils.argparse_utils": ["FlexibleArgumentParser"],
}


def layer_class(architecture, framework="vllm"):
    """(``module:Class`` or None, candidates) of the framework's decoder layer of an architecture."""
    import frameworks
    if frameworks.get(framework).name == "sglang":
        return frameworks.sglang_layer_class(architecture)
    from vllm.model_executor.models.registry import _VLLM_MODELS
    import torch
    entry = _VLLM_MODELS.get(architecture)
    if not entry:
        return None, []
    # Registry entries are relative to vllm.model_executor.models or already absolute ("vllm.models.x",
    # as vLLM's own registry._resolve_module_name accepts).
    mod_name = entry[0] if entry[0].startswith("vllm.") else f"vllm.model_executor.models.{entry[0]}"
    mod = importlib.import_module(mod_name)
    # A package entry can re-export the model class from a platform submodule (deepseek_v4 ->
    # deepseek_v4.amd.model on ROCm): look where the architecture class is defined too.
    mods = [mod]
    arch_cls = getattr(mod, entry[1], None) if len(entry) > 1 else None
    home = getattr(arch_cls, "__module__", None)
    if home and home != mod_name:
        mods.append(importlib.import_module(home))
    cands = []
    for m in mods:
        cands += [f"{m.__name__}:{n}" for n, c in sorted(vars(m).items())
                  if isinstance(c, type) and issubclass(c, torch.nn.Module) and c.__module__ == m.__name__
                  and n.endswith("DecoderLayer")]
    cands = sorted(set(cands))
    return (cands[0] if len(cands) == 1 else None), cands


def framework_info(name, src, digest):
    import importlib.metadata as md
    try:
        version = md.version(name)
    except md.PackageNotFoundError:
        version = ""
    m = re.search(r"\+g([0-9a-f]{7,40})", version)
    src_commit, src_err = "", ""
    if src:
        # -c safe.directory=*: the image's checkout is root-owned; run as root in a container whose owner differs,
        # plain git refuses ("dubious ownership") and src_commit came out '' silently
        r = subprocess.run(["git", "-c", "safe.directory=*", "-C", src, "rev-parse", "HEAD"],
                           capture_output=True, text=True)
        src_commit = r.stdout.strip() if r.returncode == 0 else ""
        if not src_commit:
            src_err = (r.stderr or "").strip()[-300:] or f"exit {r.returncode}"
    info = {"name": name, "commit": m.group(1) if m else version, "src_commit": src_commit,
            "image_digest": digest, "version": version}
    if src_commit and info["commit"] and not src_commit.startswith(info["commit"]):
        info["note"] = (f"framework_src is at {src_commit[:12]} but the installed {name} is {info['commit']}: "
                        "read the source at the installed commit")
    if src_err:
        info["src_commit_note"] = f"git rev-parse HEAD in {src} failed: {src_err}"
    if version:
        # V1: the image's aiter / triton / torch (the installed framework is the one recorded: read here)
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        import frameworks as FW
        info["packages"] = FW.installed_packages()
    return info


def device_identity(gpu_lock, pool):
    tool = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "scripts", "gpu_identity.py")
    r = subprocess.run(["bash", gpu_lock, str(pool), sys.executable, tool], capture_output=True, text=True)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
    if r.returncode or not lines:
        raise SystemExit(f"gpu_identity failed (exit {r.returncode}): {(r.stderr or r.stdout)[-1500:]}")
    return json.loads(lines[-1])


def _env_pairs(items):
    out = {}
    for it in items or []:
        k, sep, v = it.partition("=")
        if not sep:
            raise SystemExit(f"--env wants K=V, got {it!r}")
        out[k] = v
    return out


def deploy(serve_flags, env, model, framework="vllm"):
    import frameworks
    if frameworks.get(framework).name == "sglang":
        eng, unknown = frameworks.sglang_engine_kwargs(serve_flags, model)
        return {"serve_flags": list(serve_flags), "env": env, "engine": eng, "unknown_flags": unknown}
    import freeze_layer
    eng = freeze_layer.engine_kwargs(serve_flags, model)
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    p = FlexibleArgumentParser()
    p = EngineArgs.add_cli_args(p) or p
    _, unknown = p.parse_known_args(["--model", model] + list(serve_flags))
    return {"serve_flags": list(serve_flags), "env": env, "engine": eng,
            "unknown_flags": [u for u in unknown if u.startswith("-")]}


def _load_json(path, what):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"KF pack: cannot read {what} ({path}): {exc}")


def _need(meta, key, why):
    if meta.get(key) in (None, "", [], {}):
        raise SystemExit(f"KF pack meta.json has no {key!r} ({why})")
    return meta[key]


def _pack_prefix(meta, index):
    """``(prefix, meta field)`` of the layer's served module path in a KF pack (``served_prefix.from_pack``)."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import served_prefix
    return served_prefix.from_pack(meta, index)


def kf_init_args(pack, a):
    """``(freeze_layer init argv, kf facts)`` of the KF L4 info pack ``pack`` (its ``meta.json`` and, when
    present, ``kernels/requested_kernel.json``) and the from-kf flags ``a``. What the pack does not say (this
    machine's GPUs and lock, a model path that is not here) comes from flags or is an error; values the pack
    gives twice must agree."""
    meta = _load_json(os.path.join(pack, "meta.json"), "meta.json")
    req_path = os.path.join(pack, "kernels", "requested_kernel.json")
    req = _load_json(req_path, "kernels/requested_kernel.json") if os.path.exists(req_path) else {}
    level = meta.get("level") or req.get("level")
    if level != "L4":
        raise SystemExit(f"KF pack level is {level!r}: from-kf takes an L4 (decoder layer) pack")
    regime = _need(meta, "regime", "the deployed framework, serve flags and environment")
    if not isinstance(regime, dict):
        raise SystemExit("KF pack meta.regime is not an object")
    target = _need(meta, "target_callable", "the layer callable the task freezes")
    if req.get("target_callable") and req["target_callable"] != target:
        raise SystemExit(f"KF pack: meta.target_callable {target!r} != requested_kernel.target_callable "
                         f"{req['target_callable']!r}")
    widths = [int(x) for x in _need(meta, "widths", "the decode widths")]
    contexts = [int(x) for x in _need(meta, "context_buckets", "the context buckets")]
    for key, mine in (("widths", widths), ("context_buckets", contexts)):
        if req.get(key) is not None and [int(x) for x in req[key]] != mine:
            raise SystemExit(f"KF pack: meta.{key} {mine} != requested_kernel.{key} {req[key]}")
    cases = []
    for c in meta.get("cases") or []:
        if c.get("weight") is None:
            raise SystemExit(f"KF pack: case {c.get('sig')!r} has no weight")
        if int(c["width"]) not in widths or int(c["context"]) not in contexts:
            raise SystemExit(f"KF pack: case {c.get('sig')!r} (width {c['width']}, context {c['context']}) is outside "
                             "meta.widths x meta.context_buckets")
        cases.append({k: c[k] for k in ("sig", "step_type", "width", "context", "weight") if k in c})
    tp = int(_need(meta, "tp", "the tensor-parallel size"))
    eng_tp = (regime.get("engine") or {}).get("tp_size")
    if eng_tp is not None and int(eng_tp) != tp:
        raise SystemExit(f"KF pack: meta.tp {tp} != regime.engine.tp_size {eng_tp}")
    gpus = req.get("required_gpu_count", meta.get("required_gpu_count"))
    if gpus is not None and int(gpus) != tp:
        raise SystemExit(f"KF pack: required_gpu_count {gpus} != tp {tp} (the layer task runs one TP group)")
    serve_flags = regime.get("serve_flags")
    if not serve_flags:
        raise SystemExit("KF pack meta.regime has no serve_flags")
    serve_flags = shlex.split(serve_flags) if isinstance(serve_flags, str) else [str(x) for x in serve_flags]
    deploy_env = {str(k): str(v) for k, v in (regime.get("env") or {}).items()}
    fw = dict(meta.get("framework") or {})
    if not fw.get("commit"):
        # a pack that records the version only (kf_mono handoff): the commit its +g<hash> names, as framework_info
        # records it on the plan path (verify_freeze checks meta.framework.commit against the installed build)
        m = re.search(r"\+g([0-9a-f]{7,40})", str(fw.get("version") or ""))
        if m:
            fw["commit"] = m.group(1)
    name = regime.get("framework") or fw.get("name")
    if not name:
        raise SystemExit("KF pack names no framework (meta.regime.framework / meta.framework.name)")
    variants = meta.get("layer_variants") or {}
    if a.variant:
        idxs = variants.get(a.variant)
        if not isinstance(idxs, list) or not idxs or not all(isinstance(i, int) for i in idxs):
            raise SystemExit(f"KF pack meta.layer_variants has no layer list {a.variant!r}: "
                             f"{sorted(k for k, v in variants.items() if isinstance(v, list))}")
        rep = (variants.get("representative_per_variant") or {}).get(a.variant)
    else:
        idxs = [int(i) for i in _need(meta, "layer_indices", "the layers of the kind (or pass --variant)")]
        rep = meta.get("representative_index")
    index = a.index if a.index is not None else rep
    if index is None:
        raise SystemExit("KF pack gives no representative layer for this kind: pass --index")
    if int(index) not in idxs:
        raise SystemExit(f"representative layer {index} is not one of the kind's layers {idxs}")
    kind = a.kind or a.variant or meta.get("layer_kind")
    if not kind:
        raise SystemExit("KF pack meta has no layer_kind: pass --kind")
    model = a.model or meta.get("model_path") or ""
    if not model or not os.path.isdir(model):
        raise SystemExit(f"model {model!r} (meta.model_path or --model) is not a directory here: pass --model")
    gpu_lock = a.gpu_lock or os.environ.get("GPU_LOCK", "")
    if not gpu_lock:
        raise SystemExit("--gpu-lock (or $GPU_LOCK) is required: the pack does not name this machine's GPU lock")
    spec_k = pack_spec_k(regime, serve_flags, name)
    cases, excluded, widths, contexts, reqs = phase_split(cases, widths, contexts, spec_k, framework=name)
    prefix = a.prefix
    if not prefix:
        # the served module path the pack names (meta / live_call_path layer_prefix, module_path, ...) beats an
        # inference from the checkpoint (freeze_layer init infers when neither is given)
        prefix, _field = _pack_prefix(meta, index)
    if reqs and a.widths:
        raise SystemExit("from-kf --widths: a speculative-decode pack freezes target_verify cases only (their widths "
                         "are the pack's request counts x (k + 1)); narrow it with --contexts")
    # the grid of a verify pack is its cases' token widths (reqs x q); a decode pack's, its decode widths
    gw = sorted({int(c["width"]) for c in cases}) if reqs else widths
    cases, grid, gw, contexts = grid_override(cases, gw, contexts, a.widths, a.contexts)
    if not reqs:
        widths = gw
    gfx = meta.get("gfx") or ""
    if not gfx and a.deterministic:     # the pack has no gfx: the run's plan_draft.json (freeze_plan) may
        gfx, where = FR.plan_gfx(os.path.dirname(os.path.abspath(a.out)))
        if gfx:
            print(f"[freeze_plan] --deterministic: gfx {gfx} from {where}", file=sys.stderr)
    freeze_flags, freeze_env, applied = freeze_regime_of(serve_flags, deploy_env, regime, a, name, model, gfx)
    argv = ["init", "--ut-mode", "lite", "--kind", kind, "--target", target, "--index", str(int(index)),
            "--layer-indices", ",".join(str(int(i)) for i in idxs), "--model", model, "--tp", str(tp),
            "--tp-groups", a.tp_groups, "--gpu-pool", a.gpu_pool, "--contexts", ",".join(map(str, contexts)),
            "--widths", ",".join(map(str, widths)), "--steps", str(a.steps), "--tol", str(a.tol),
            "--framework", str(name), "--framework-info", json.dumps(fw), "--gpu-lock", gpu_lock]
    if reqs:    # target_verify cases kept (a pack without one: the argv is what it was)
        argv += ["--spec-k", str(int(spec_k)), "--verify-reqs", ",".join(map(str, reqs))]
    for k, v in (("--prefix", prefix), ("--gfx", meta.get("gfx") or ""), ("--workload", a.workload),
                 ("--compress-ratios", a.compress_ratios)):
        if v:
            argv += [k, str(v)]
    if a.random_draws is not None:
        argv += ["--random-draws", str(a.random_draws)]
    if getattr(a, "synth_ref_timeout", None) is not None:
        argv += ["--synth-ref-timeout", str(a.synth_ref_timeout)]
    for k, v in freeze_env.items():
        argv += ["--env", f"{k}={v}"]
    deploy = FR.regime_record(serve_flags, deploy_env)
    argv += ["--deploy-regime", json.dumps(deploy)]
    if applied:
        argv += ["--freeze-overrides", json.dumps(applied)]
    if a.no_preflight:
        argv += ["--no-preflight"]
    kf = {"pack": os.path.abspath(pack), "regime": regime, "cases": cases, "target_callable": target,
          "required_gpu_count": int(gpus) if gpus is not None else tp, "layer_variants": variants,
          "live_call_path": meta.get("live_call_path"), "deploy_regime": deploy}
    if excluded:
        kf.update(excluded)
    if grid:
        kf["grid_override"] = grid
    return argv + ["--"] + freeze_flags, kf


def _ints(text, what):
    try:
        out = [int(x) for x in str(text).split(",") if x.strip()]
    except ValueError:
        raise SystemExit(f"{what} wants a comma list of integers, got {text!r}")
    if not out or any(x < 1 for x in out):
        raise SystemExit(f"{what} wants a non-empty comma list of positive integers, got {text!r}")
    return out


def grid_override(cases, widths, contexts, want_widths="", want_contexts=""):
    """A3: ``(cases, record, widths, contexts)`` with ``--widths`` / ``--contexts`` (comma lists; empty = the pack's,
    after ``decode_split``) replacing the grid. Cases outside the new grid are dropped from the workload
    (``record.dropped_cases`` / ``dropped_weight``); grid points no kept case covers are ``record.missing_points``,
    and with any of them the workload is uniform over the grid (``record.weighting`` = ``uniform`` + ``why``; else
    ``pack``). ``record`` is None without an override (nothing changes)."""
    if not want_widths and not want_contexts:
        return cases, None, widths, contexts
    nw = _ints(want_widths, "--widths") if want_widths else list(widths)
    nc = _ints(want_contexts, "--contexts") if want_contexts else list(contexts)
    keep = [c for c in cases if int(c["width"]) in nw and int(c["context"]) in nc]
    drop = [c for c in cases if c not in keep]
    rec = {"widths": nw, "contexts": nc, "from_widths": list(widths), "from_contexts": list(contexts),
           "dropped_cases": [{k: c.get(k) for k in ("sig", "step_type", "width", "context", "weight")} for c in drop],
           "dropped_weight": sum(float(c["weight"]) for c in drop)}
    have = {(int(c["width"]), int(c["context"])) for c in keep}
    missing = [[w, c] for w in nw for c in nc if (w, c) not in have]
    rec["missing_points"] = missing
    if cases and missing:
        # a grid point without a pack case would get weight 0 (captured and timed, never counted): the pack's
        # weights do not describe this grid, the workload is uniform over it (kf_workload)
        rec["weighting"] = "uniform"
        rec["why"] = (f"no pack case kept ({len(cases)} dropped)" if not keep else
                      f"{len(missing)} of {len(nw) * len(nc)} grid points have no pack case "
                      f"({', '.join(f'w{w}_ctx{c}' for w, c in missing[:6])}{', ...' if len(missing) > 6 else ''})")
    else:
        rec["weighting"] = "pack"
    return keep, rec, nw, nc


def kf_workload(kf):
    """The ``kf_workload.json`` of a from-kf spec's ``kf`` (no ``--workload``): the pack's case weights summed per
    ``w<width>_ctx<context>``. K3 (decode only) and A3 (``--widths`` / ``--contexts``) narrow the cases; the kept
    weights are then normalized to sum 1, and ``normalization`` says what was left out. When the override grid has a
    point no kept pack case covers (a context the pack never measured: such a point would be captured and timed with
    weight 0), the pack's weights do not describe the grid: the workload is uniform over the grid's points
    (``grid_override.weighting`` = ``uniform``, set by ``grid_override``)."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import ut_manifest
    weights = {}
    vq = (kf.get("verify") or {}).get("q")
    tag = f"q{int(vq)}" if vq else ""

    def sig_of(c):
        # a target_verify case: w<T>_ctx<C>_q<Q> (T = reqs x q tokens); a decode case: w<width>_ctx<C>
        if tag and ut_manifest.is_verify(c.get("step_type")):
            return ut_manifest.sig_of(c["width"], c["context"], tag)
        return ut_manifest.sig_of(c["width"], c["context"])
    for c in kf["cases"]:
        sig = sig_of(c)
        weights[sig] = weights.get(sig, 0.0) + float(c["weight"])
    wl = {"weights": weights, "evidence": os.path.join(kf["pack"], "meta.json") + " cases[].weight"}
    grid = kf.get("grid_override") or {}
    excluded = bool(kf.get("excluded_step_types"))
    if not excluded and not grid.get("dropped_cases") and grid.get("weighting") != "uniform":
        return wl
    notes = []
    if grid.get("weighting") == "uniform":
        pts = [ut_manifest.sig_of(w, c, tag) if tag else ut_manifest.sig_of(w, c)
               for w in grid["widths"] for c in grid["contexts"]]
        wl["weights"] = {k: 1.0 / len(pts) for k in pts}
        wl["evidence"] = f"uniform over --widths x --contexts ({grid['why']}); pack: {wl['evidence']}"
        notes.append(f"uniform over the --widths x --contexts grid ({len(pts)} points): {grid['why']}")
    else:
        total = sum(weights.values())
        if total > 0:
            wl["weights"] = {k: v / total for k, v in weights.items()}
        kept = ("target_verify cases" if kf.get("verify") else "decode cases") if excluded else "cases"
        if grid.get("dropped_cases"):
            kept += " inside --widths x --contexts"
        notes.append(f"{kept} only, weight / sum(their weights)" if total > 0 else "none: the kept weights sum to 0")
    if excluded:
        # K3: the excluded weight goes to no other phase
        wl.update(excluded_step_types=kf["excluded_step_types"], excluded_weight=kf["excluded_weight"])
    if grid:
        wl["grid_override"] = {k: grid.get(k) for k in ("widths", "contexts", "dropped_weight", "missing_points",
                                                        "weighting")}
        if grid.get("dropped_cases") and grid.get("weighting") != "uniform":
            notes.append(f"the --widths x --contexts grid dropped pack weight {grid['dropped_weight']:g}")
    wl["normalization"] = "; ".join(notes)
    return wl


def freeze_regime_of(serve_flags, env, regime, a, framework, model, gfx):
    """A3: ``(freeze serve flags, freeze env, applied overrides)`` of the pack's deployment regime: the pack's
    ``regime.freeze_overrides``, then ``--deterministic`` (knowledge/deterministic_regimes.json for the framework, the
    model's architecture and ``meta.gfx``), then the explicit ``--env`` / ``--drop-env`` / ``--drop-flag`` /
    ``--serve-flag`` (freeze_regime.py). Nothing given: the deployment regime unchanged, nothing applied."""
    steps = []
    if regime.get("freeze_overrides") is not None:
        steps.append(("pack", regime["freeze_overrides"]))
    try:
        if a.deterministic:
            ov = FR.deterministic_override(framework, FR.model_architecture(model), gfx)
            if not ov.get("verified"):
                print(f"[freeze_plan] --deterministic: entry {ov.get('key')} is not verified for this model "
                      f"({ov.get('evidence')})", file=sys.stderr)
            steps.append(("deterministic", ov))
        steps.append(("cli", FR.cli_override(a.env, a.drop_env, a.drop_flag, a.serve_flag)))
        return FR.compose(serve_flags, env, steps)
    except FR.RegimeError as exc:
        raise SystemExit(f"from-kf: {exc}")


EXCLUDED_REASON = "the layer UT builds decode batches only (ForwardMode.DECODE / max_query_len=1)"
# per step type, why from-kf does not freeze it (target_verify only when its k is unknown / does not divide the width)
EXCLUDED_REASONS = {
    "draft": "the speculative draft step runs the MTP / draft module's own layer (e.g. GLM-5.3 layers.45), not this "
             "layer; the layer UT builds target_verify batches of this layer",
    "prefill_chunk": "the layer UT builds decode or target_verify batches only (no prefill chunk)",
}
VERIFY_NO_K = ("target_verify needs the speculative token count k (num_speculative_tokens of the pack's serve flags' "
               "--speculative-config, vLLM) and width % (k + 1) == 0; the layer UT builds vLLM verify "
               "batches only")


def pack_spec_k(regime, serve_flags, framework):
    """num_speculative_tokens k of a KF pack's deployment, None when it cannot be derived or the framework is not
    vLLM (the layer UT builds target_verify batches for vLLM only): the serve flags' ``--speculative-config`` (the
    vehicle and every leg are built from them); ``regime.speculative.num_speculative_tokens``, when given, must agree.""" 
    if str(framework or "").lower() != "vllm":
        return None
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import freeze_layer
    try:
        k = freeze_layer.serve_spec_k(serve_flags)
    except ValueError as exc:
        raise SystemExit(f"KF pack: {exc}")
    sp = (regime or {}).get("speculative")
    k2 = sp.get("num_speculative_tokens") if isinstance(sp, dict) else None
    if k is not None and k2 is not None and int(k2) != k:
        raise SystemExit(f"KF pack: --speculative-config num_speculative_tokens {k} != regime.speculative "
                         f"num_speculative_tokens {k2}")
    return k     # regime.speculative alone is not enough: the freeze's serve flags must carry the config itself


SPEC_DECODE_REASON = ("a decode row of a speculative-decode deployment is a spec row (vLLM MambaHybridModelState: "
                      "num_decode_draft_tokens 0, the previous step's accepted offset applied), not the plain decode "
                      "batch the layer UT builds; the task freezes the target_verify batches")


def phase_split(cases, widths, contexts, spec_k=None, framework=None):
    """``(kept cases, kf exclusion keys, decode widths, contexts, verify request counts)``. Without ``spec_k`` (no
    speculative config, or not vLLM) this is exactly ``decode_split`` (and [] requests). With ``spec_k`` (a vLLM pack
    whose serve flags carry a speculative config): the ``target_verify`` cases whose width (tokens) is a multiple of
    q = spec_k + 1 are kept as verify cases of width / q requests; every other case is excluded with its reason --
    decode too (``SPEC_DECODE_REASON``: in that deployment a decode row is a spec row). A spec pack without such a
    verify case is an error."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import ut_manifest
    if not spec_k:
        return decode_split(cases, widths, contexts) + ([],)
    q = int(spec_k) + 1
    ver = [c for c in cases if ut_manifest.is_verify(c.get("step_type")) and int(c["width"]) % q == 0]
    vid = {id(c) for c in ver}
    drop = [c for c in cases if id(c) not in vid]

    def reason(c):
        st = c.get("step_type")
        if ut_manifest.is_decode(st):
            return f"step_type {st or 'decode'}: {SPEC_DECODE_REASON}"
        if ut_manifest.is_verify(st):
            return f"step_type {st}: {VERIFY_NO_K}"
        return f"step_type {st}: " + EXCLUDED_REASONS.get(str(st), EXCLUDED_REASON)

    if not ver:
        types = sorted({str(c.get("step_type") or "decode") for c in cases})
        raise SystemExit(f"KF pack: speculative config num_speculative_tokens {spec_k} but no target_verify case of a "
                         f"width divisible by q = {q} (step_types {types}); {SPEC_DECODE_REASON}")
    reqs = sorted({int(c["width"]) // q for c in ver})
    rec = {}
    if drop:
        rec = {"excluded_cases": [{"sig": c.get("sig"), "step_type": c.get("step_type") or "decode",
                                   "width": c["width"], "context": c["context"], "weight": c["weight"],
                                   "reason": reason(c)} for c in drop],
               "excluded_step_types": sorted({str(c.get("step_type") or "decode") for c in drop}),
               "excluded_weight": sum(float(c["weight"]) for c in drop),
               "pack_widths": list(widths), "pack_context_buckets": list(contexts)}
    rec["verify"] = {"k": int(spec_k), "q": q, "reqs": reqs, "widths": sorted({int(c["width"]) for c in ver})}
    kc = {int(c["context"]) for c in ver}
    return ver, rec, [], [x for x in contexts if x in kc], reqs


def decode_split(cases, widths, contexts):
    """K3: ``(decode cases, kf exclusion keys, widths, contexts)`` of a pack's validated ``cases``. Decode = step_type
    absent, empty or ``decode`` (ut_manifest.is_decode); every other step type (``prefill_chunk``, ``target_verify``,
    ``draft``) is not frozen. With exclusions the widths / contexts narrow to the ones decode cases use (meta order;
    the raw lists stay in ``pack_widths`` / ``pack_context_buckets``); without, everything is returned unchanged and
    no key is added. A pack with cases and no decode one is an error."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import ut_manifest
    keep = [c for c in cases if ut_manifest.is_decode(c.get("step_type"))]
    drop = [c for c in cases if not ut_manifest.is_decode(c.get("step_type"))]
    if not drop:
        return cases, {}, widths, contexts
    types = sorted({str(c["step_type"]) for c in drop})
    if not keep:
        raise SystemExit(f"KF pack: no decode case (step_types {types}); the layer UT freezes decode only "
                         f"({EXCLUDED_REASON})")
    rec = {"excluded_cases": [{"sig": c.get("sig"), "step_type": c["step_type"], "width": c["width"],
                               "context": c["context"], "weight": c["weight"],
                               "reason": f"step_type {c['step_type']}: {EXCLUDED_REASON}"} for c in drop],
           "excluded_step_types": types, "excluded_weight": sum(float(c["weight"]) for c in drop),
           "pack_widths": list(widths), "pack_context_buckets": list(contexts)}
    if any(c.get("step_type") in (None, "") for c in keep):
        rec["step_type_default"] = "no step_type: decode"
    kw, kc = {int(c["width"]) for c in keep}, {int(c["context"]) for c in keep}
    return keep, rec, [w for w in widths if w in kw], [x for x in contexts if x in kc]


def glue_flag_values(argv, opts):
    """``argv`` with ``OPT VALUE`` written ``OPT=VALUE`` for ``opts``: their values are serve flags (``--drop-flag
    --enable-prefix-caching``), which argparse would otherwise take for options of its own."""
    out, i = [], 0
    argv = list(argv)
    while i < len(argv):
        if argv[i] in opts and i + 1 < len(argv):
            out.append(f"{argv[i]}={argv[i + 1]}")
            i += 2
            continue
        out.append(argv[i])
        i += 1
    return out


def from_kf(argv):
    """``freeze_plan.py from-kf <pack>``: write the pack's ``freeze_spec.json`` (``freeze_layer init --ut-mode
    lite`` builds it, so it is the direct path's spec) plus ``kf`` = the pack's regime, cases with their weights,
    target_callable, required_gpu_count, layer_variants and live_call_path. Without ``--workload`` the cases'
    weights (summed per (width, context)) become the task's workload: ``<out dir>/kf_workload.json``. Decode only
    (K3, ``decode_split``): cases of another step_type go to ``kf.excluded_cases`` / ``excluded_step_types`` /
    ``excluded_weight``, the widths / contexts narrow to the decode cases' and the workload weights are the decode
    weights normalized to sum 1 (+ ``normalization``, ``excluded_step_types``, ``excluded_weight``). A pack without a
    non-decode case writes exactly what it wrote before."""
    ap = argparse.ArgumentParser(prog="freeze_plan.py from-kf", description=from_kf.__doc__)
    ap.add_argument("pack", help="the KF L4 info pack dir (meta.json, kernels/requested_kernel.json)")
    ap.add_argument("--out", default="freeze_spec.json", help="where to write the spec (the task's freeze_spec.json)")
    ap.add_argument("--variant", default="", help="a meta.layer_variants list (default: meta.layer_indices)")
    ap.add_argument("--kind", default="", help="the kind name (default: --variant, else meta.layer_kind)")
    ap.add_argument("--index", type=int, default=None, help="representative layer (default: the pack's)")
    ap.add_argument("--model", default="", help="the checkpoint here (default: meta.model_path)")
    ap.add_argument("--tp-groups", required=True, help="this machine's TP group(s), e.g. 4+5")
    ap.add_argument("--gpu-pool", required=True)
    ap.add_argument("--gpu-lock", default="")
    ap.add_argument("--prefix", default="",
                    help="the layer's served module prefix (default: the pack's meta layer_prefix / module_path / "
                         "live_call_path field, else inferred from the checkpoint by freeze_layer init)")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--workload", default="", help="workload JSON (default: the pack's cases[].weight)")
    ap.add_argument("--compress-ratios", default="")
    ap.add_argument("--random-draws", type=int, default=None)
    ap.add_argument("--synth-ref-timeout", type=int, default=None,
                    help="seconds of one live-reference generation (spec synth_ref_timeout; default: estimated from "
                         "the cases and contexts, >= 3600; $MK_SYNTH_REF_TIMEOUT wins at run time)")
    # A3: the freeze regime (and grid) when the pack's deployment regime is not deterministic enough to be the oracle
    ap.add_argument("--env", action="append", default=[], metavar="K=V",
                    help="freeze env: set / override K (repeat); the pack's env stays the deployment regime")
    ap.add_argument("--drop-env", action="append", default=[], metavar="K", help="freeze env: remove K (repeat)")
    ap.add_argument("--drop-flag", action="append", default=[], metavar="FLAG",
                    help="freeze serve flags: remove FLAG and its value (repeat)")
    ap.add_argument("--serve-flag", action="append", default=[], metavar="FLAG[=VALUE]",
                    help="freeze serve flags: add FLAG, or set FLAG to VALUE (replacing it; repeat)")
    ap.add_argument("--deterministic", action="store_true",
                    help="apply the known deterministic freeze regime of (framework, model architecture, meta.gfx) "
                         "from knowledge/deterministic_regimes.json (before --env / --drop-flag / --serve-flag)")
    ap.add_argument("--widths", default="", help="comma list: freeze these widths instead of the pack's (a grid point "
                    "without a pack case makes the workload uniform over the grid, with a warning)")
    ap.add_argument("--contexts", default="", help="comma list: freeze these contexts instead of the pack's (as "
                    "--widths)")
    ap.add_argument("--no-preflight", action="store_true", help="A4: freeze_spec.preflight = false")
    a = ap.parse_args(glue_flag_values(argv, ("--drop-flag", "--serve-flag")))
    if a.synth_ref_timeout is not None and a.synth_ref_timeout < 1:
        ap.error("--synth-ref-timeout must be >= 1 (seconds)")
    init_argv, kf = kf_init_args(a.pack, a)
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import contextlib
    import io
    import tempfile
    import freeze_layer
    out = os.path.abspath(a.out)
    grid = kf.get("grid_override")
    if not a.workload and (kf["cases"] or (grid or {}).get("dropped_cases")):
        wl = kf_workload(kf)
        if grid and grid.get("weighting") == "uniform":
            print(f"[freeze_plan] WARNING: {grid['why']}: the workload is uniform over the --widths x --contexts grid "
                  "(kf.grid_override, kf_workload.json normalization); pass --workload to weight it yourself",
                  file=sys.stderr)
        wl_path = os.path.join(os.path.dirname(out), "kf_workload.json")
        os.makedirs(os.path.dirname(wl_path), exist_ok=True)
        with open(wl_path + ".tmp", "w") as fh:
            json.dump(wl, fh, indent=2)
            fh.write("\n")
        os.replace(wl_path + ".tmp", wl_path)
        i = init_argv.index("--")
        init_argv = init_argv[:i] + ["--workload", wl_path] + init_argv[i:]
    with tempfile.TemporaryDirectory() as tmp:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = freeze_layer.main(init_argv[:1] + ["--task", tmp] + init_argv[1:])
        if rc:
            raise SystemExit(f"freeze_layer init failed ({rc}): {buf.getvalue()[-1500:]}")
        with open(os.path.join(tmp, "freeze_spec.json")) as fh:
            spec = json.load(fh)
    if not a.prefix:
        _p, field = _pack_prefix(_load_json(os.path.join(a.pack, "meta.json"), "meta.json"), spec["index"])
        if field:
            spec.update(prefix_source="kf_pack", prefix_evidence=f"{kf['pack']}/meta.json {field}")
    spec["kf"] = kf
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".tmp", "w") as fh:
        json.dump(spec, fh, indent=2)
        fh.write("\n")
    os.replace(out + ".tmp", out)
    print(json.dumps(spec, indent=2))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["from-kf"]:
        return from_kf(argv[1:])
    flags = []
    if "--" in argv:
        i = argv.index("--")
        argv, flags = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--exp-root", required=True)
    ap.add_argument("--tp", type=int, required=True)
    ap.add_argument("--gpu-lock", required=True)
    ap.add_argument("--gpu-pool", required=True)
    ap.add_argument("--framework", default="", help="vllm | sglang (default: detected in this image, else vllm; "
                    "an explicit name the image does not run is an error)")
    ap.add_argument("--framework-src", default="")
    ap.add_argument("--image-digest", default="")
    ap.add_argument("--expected-gfx", default="")
    ap.add_argument("--env", action="append", default=[], help="deployed environment K=V (repeat)")
    ap.add_argument("--eval-dir", default="", help="reuse this run dir (a resumed plan)")
    a = ap.parse_args(argv)
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import frameworks
    import fw_detect
    det = fw_detect.detect(src_commit=None, framework_src=a.framework_src or None) if fw_detect.enabled() else None
    fw = frameworks.get(fw_detect.resolve_name(a.framework, det=det))   # unknown / undetectable mismatch exits here
    if not flags:
        raise SystemExit("pass the deployed serve flags after --")

    dev = device_identity(a.gpu_lock, a.gpu_pool)
    if a.expected_gfx and dev.get("gfx") != a.expected_gfx:
        raise SystemExit(f"device is {dev.get('gfx')}, EXPECTED_GFX={a.expected_gfx}: stop")
    model = os.path.abspath(a.model)
    eval_dir = os.path.abspath(a.eval_dir) if a.eval_dir else os.path.join(
        os.path.abspath(a.exp_root), f"mono_{os.path.basename(model.rstrip('/'))}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(eval_dir, exist_ok=True)
    with open(os.path.join(model, "config.json")) as fh:
        cfg = json.load(fh)
    arch = (cfg.get("architectures") or [""])[0]
    try:
        cls, cands = layer_class(arch, fw.name)
    except Exception as exc:  # the plan agent finds the class by hand; the rest of the draft still helps
        cls, cands = None, [f"ERROR resolving the decoder layer class: {exc!r}"]
    out = {"eval_dir": eval_dir, "device": dev,
           "framework": framework_info(fw.name, a.framework_src, a.image_digest),
           "deploy": deploy(flags, _env_pairs(a.env), model, fw.name),
           "architecture": arch, "layer_class": cls, "layer_class_candidates": cands,
           "draft_kinds": draft_kinds(cfg)}
    if det is not None:
        out["framework_detected"] = det      # fw_port A: record only
    tmp = os.path.join(eval_dir, "plan_draft.json.tmp")
    with open(tmp, "w") as fh:
        json.dump(out, fh, indent=2)
    os.replace(tmp, os.path.join(eval_dir, "plan_draft.json"))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    sys.exit(main())
