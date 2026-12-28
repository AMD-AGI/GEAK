#!/usr/bin/env python3
# ported from: kernel_workflow/layer/scripts/freeze_layer.py @044c6464 (Freeze._base_meta:2740 regime / engine /
# framework / gfx, _prefix_capture:2885 capture serve command, prefix_maxlen:1996, write_return:3954 capabilities,
# forward_exc_guard.on_generate:227, quant_scheme_guard.on_generate:478, prefix_topk_guard.ptk_on_capture:460, sgl_fix
# r1 meta_block, the vLLM target_verify tv1 block: Freeze._base_meta:2792 + verify_spec:2108 init_problems) + frameworks.py (serve_cmd_flags:329, installed_package(s):387, _git_head:358); changes: one tool run
# in the container BEFORE the capture; the guards / r1 / prefix top-k are declared from the markers of the blocks
# <task>/layer_hooks.py carries (OLD: a generated cases.py); framework info from the installed distribution (OLD:
# --framework-info), image digest from --image-digest / $IMAGE_DIGEST, gfx from the KFD topology (no GPU context).
# UNPINNED method tool.
"""Write the deployment record of ``meta.json`` that scaffold cannot derive (OLD ``freeze_layer`` init + capture,
``Freeze._base_meta``), inside the framework container, BEFORE ``mkut.py run --step capture``:

  meta.regime          hooks/fw_vllm.deployed_regime | hooks/fw_sglang.sglang_deployed_regime(serve_flags, env, model,
                       tp) + regime.engine = the engine kwargs of the prefix vehicle's serve command (OLD: the capture
                       server command of the cut, eager: vLLM --enforce-eager -O0, SGLang the eager flags the installed
                       launcher accepts; --max-model-len / --context-length = the prefix max length when not deployed)
  meta.framework       {name, version, commit (+g<sha> of the version, else the source checkout), src_commit,
                       image_digest, packages {aiter, triton, torch}}
  meta.gfx             the GPU arch (KFD topology; --gfx overrides)
  meta.capabilities    multi_rank.world_size = tp
  meta.forward_exc_guard = 1     vLLM, layer_hooks.py carries the forward exception guard block (GLM-I13)
  meta.quant_scheme_guard = 2    layer_hooks.py carries the quant scheme guard block (GLM-I17)
  meta.prefix_topk               layer_hooks.py carries the prefix top-k block (GLM-I11; write_cases stamps cases.json)
  meta.sgl_fix                   SGLang, layer_hooks.py installs the r1 repairs: hooks/cases_sglang_r1.meta_block()
  meta.vllm_tv                   vLLM, layer_hooks.py installs the target_verify generation tv1 (cases_vllm_tv prelude):
                                 hooks/cases_vllm_tv.meta_block() (+ the keys plan_controls wrote, kept); first the OLD
                                 init refusals cases_vllm_tv.init_problems (hybrid model, no decode phase, speculative
                                 flag form / JSON / method, DCP) and the registry's static problems

  python3 -B layer/tools/deploy_meta.py --task T [--image-digest sha256:..] [--gfx gfxNNN] [--framework-src DIR]
                                        [--print]

``regime.engine`` and ``regime.env`` are in the live reference's cache key (mk_ut/synth_ref.cache_key): run this before
the capture and re-run the capture after any change. A declaration whose block layer_hooks.py does not carry is
removed (printed). ``meta.stage_boundaries_captured`` is not written here: the capture records the layer's direct
children by default; ``examples/tools/generate_meta.py`` copies them from the reference after it. ``--print`` writes
nothing. The image digest is the container's image id on the host (``docker inspect --format '{{.Image}}' <c>``).

SGLang DeepSeek-V4 (``meta.layer_harness`` ``cases_sglang_dsv4_mt``, MKUT8 T05; OLD ``_base_meta`` DSv4 block):
``meta.sgl_dsv4`` = ``hooks/sgl_dsv4.meta_block(config.json, gfx)`` (refused by ``sgl_dsv4.meta_problems``: gfx95x,
another KV format), ``meta.pool_parallel`` 2, and the env pin: ``facts/sgl_dsv4_env_pin.json`` (SGLang's own env
resolution on the task's GPU, the probe ``bash $GPU_LOCK group:<ids> -- python3 -B <task>/hooks/prefix_live_sglang_r1.py
resolve-env --task <task>``) applied into ``meta.regime.env`` + ``meta.sgl_dsv4.env_pin`` (``sgl_dsv4.apply_env_pin``).
Order: deploy_meta (no fact: no pin, a note) -> the probe -> deploy_meta again (pins). The probe refuses a meta that
already carries a pin: ``--no-env-pin`` writes the meta without it first.
"""
import argparse
import importlib.util
import json
import os
import re
import subprocess
import tempfile
import sys

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUDGE = os.path.join(LAYER, "judge")
DIST = {"vllm": ("vllm",), "sglang": ("sglang",)}
PACKAGES = {"aiter": ("amd-aiter", "aiter"), "triton": ("triton", "pytorch-triton-rocm"), "torch": ("torch",)}
FREEZE_PACKAGES = ("aiter", "triton", "torch")
EXC_GUARD_MODULES = ("cases_vllm", "cases_vllm_mt")       # forward_exc_guard.CASES_MODULES
MARKERS = {"forward_exc_guard": "_mk_forward_exc_guard(", "quant_scheme_guard": "_mk_quant_scheme_guard(",
           "prefix_topk": "_mk_prefix_topk(", "sgl_fix": "cases_sglang_r1"}
QSG_VERSION = 2
PTK_META = {"rule": "logit_desc_index_asc", "version": 1}
VLLM_TV_KEY = "vllm_tv"                                    # == hooks/cases_vllm_tv.META_KEY
VLLM_TV_MARKERS = ("cases_vllm_tv", ".install(")           # cases_vllm_tv.problems: the prelude in layer_hooks.py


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


def prefix_maxlen(meta, steps):
    """OLD ``prefix_maxlen``: the largest context + the recorded steps + 256; an MT task: the largest context of every
    deployed case + steps x the largest Q (``mt_cases.tokens_needed``) + 256."""
    contexts = [int(c) for c in meta["context_buckets"]]
    if meta.get("mt") is None:
        return max(contexts) + steps + 256
    M = sys.modules.get("_dm_mt_cases") or _load("_dm_mt_cases", os.path.join(JUDGE, "mt_cases.py"))
    need = [n for e in M.deploy_grid(meta) for n in M.tokens_needed(e["ctx_list"], e["Q"], steps)]
    return max(need + [max(contexts) + steps]) + 256


# new: MKCTX1 (USER_DECISIONS 2026-12-24 22:07, option 1): the UT harness and the deployment use ONE maximum, and it
# is max_context + 1 -- the context of a step is its post-step seq_len, a server never computes a step whose seq_len
# equals its flag M (vLLM / SGLang decode and verify reach M - 1), and max_context is the largest seq_len a judged
# kernel step reached (LA handback_check.judged_contexts / context_max_problems refuse anything else at hand-back).
MAX_FLAGS = {"vllm": "--max-model-len", "sglang": "--context-length"}
SPEC_FLAGS = ("--speculative-algorithm", "--speculative-num-draft-tokens", "--speculative-config",
              "--speculative-model", "--speculative-draft-model-path")
SPEC_LINE = re.compile(r"^SPEC = (.*)$", re.M)


def _flag(flags, name):
    """The LAST value of ``name`` (the server's argparse keeps the last of a repeated flag)."""
    flags = [str(x) for x in flags or []]
    v = None
    for i, f in enumerate(flags):
        if f == name and i + 1 < len(flags):
            v = flags[i + 1]
        elif f.startswith(name + "="):
            v = f.split("=", 1)[1]
    return v


def recorded_runs(meta, steps, cap=None):
    """``[(ctx, Q, recorded steps)]`` of the deployed grid: steps - 1 recorded steps per case (the first freeze step
    is the prefill), each capped at ``cap`` (freeze_spec.max_seq_len: write_cases.cap_cases records
    min(steps - 1, (cap - ctx) / Q))."""
    rec = max(int(steps) - 1, 1)
    if meta.get("mt") is None:
        grid = [(int(c), 1) for c in meta["context_buckets"]]
    else:
        M = sys.modules.get("_dm_mt_cases") or _load("_dm_mt_cases", os.path.join(JUDGE, "mt_cases.py"))
        grid = [(max(int(x) for x in e["ctx_list"]), int(e["Q"])) for e in M.deploy_grid(meta)]
    return [(c, q, min(rec, (int(cap) - c) // q) if cap is not None else rec) for c, q in grid]


def largest_seq_len(meta, steps, cap=None):
    """The largest post-step seq_len of the recorded cases: max ctx + recorded steps x Q."""
    return max(c + n * q for c, q, n in recorded_runs(meta, steps, cap))


def context_max(task, meta, fw_name, steps, notes):
    """``{"largest_seq_len", "need_flag", "flag", "eager_per_sig"}``; refuses (SystemExit) a pinned serve-flag maximum
    != largest_seq_len + 1, or one whose largest case's last recorded step the eager leg never judges (layer_hooks
    SPEC ``eager_per_sig`` < the recorded steps). Speculative-decoding / drafter tasks: recorded, not refused (a
    verify / draft step runs past the flag: the bound is the reader's)."""
    serve = (meta.get("regime") or {}).get("serve_flags") or []
    name = MAX_FLAGS.get(fw_name, "--max-model-len")
    v = _flag(serve, name)
    try:
        flag = int(v) if v is not None else None
    except ValueError:
        raise SystemExit(f"DEPLOY_META: REFUSED {name} {v!r} is not an int")
    cap = (meta.get("_freeze_spec") or {}).get("max_seq_len")
    runs = recorded_runs(meta, steps, cap)
    big = max(c + n * q for c, q, n in runs)
    top = [n for c, q, n in runs if c + n * q == big]       # recorded steps of the cases reaching the maximum: one
                                                            # of them must be judged there (n <= eager_per_sig)
    try:
        m = SPEC_LINE.findall(open(os.path.join(task, "layer_hooks.py")).read())
        eager = json.loads(m[0]).get("eager_per_sig", 2) if len(m) == 1 else None
    except (OSError, ValueError, AttributeError):
        eager = None        # no DecoderCases SPEC line (another harness): not checked here, noted
    out = {"largest_seq_len": big, "need_flag": big + 1, "flag": flag, "eager_per_sig": eager}
    spec = any(_flag(serve, f) is not None or f in [str(x) for x in serve] for f in SPEC_FLAGS)
    phases = (meta.get("mt") or {}).get("phases") or meta.get("phases") or []
    draft = any(str(p).startswith("draft") for p in phases)
    if flag is None:
        notes.append(f"MKCTX1: the serve flags pin no {name}: pin it to {big + 1} (largest recorded seq_len {big} + 1) "
                     "-- the hand-back gate requires harness maximum == deployed maximum == max_context + 1")
    elif spec or draft:
        notes.append(f"MKCTX1: {'speculative decoding' if spec else 'a drafter task'}: a verify / draft step runs past "
                     f"{name} {flag}; harness == deployed is required, the run-time bound is the reader's")
    else:
        if flag != big + 1:
            raise SystemExit(f"DEPLOY_META: REFUSED MKCTX1: serve flag {name} {flag} != the largest recorded seq_len "
                             f"{big} + 1 (the UT harness and the deployment use one maximum, max_context + 1)")
        if eager is None:
            notes.append("MKCTX1: layer_hooks.py has no DecoderCases SPEC line: check that the harness judges the "
                         "largest case's last recorded step (the maximum)")
        elif not isinstance(eager, int) or eager < min(top):
            raise SystemExit(f"DEPLOY_META: REFUSED MKCTX1: layer_hooks SPEC eager_per_sig {eager} < the {min(top)} "
                             "recorded steps of every case reaching the maximum: no judged step reaches it "
                             "(cap the case: freeze_spec.max_seq_len, or raise eager_per_sig)")
    return out


def serve_cmd_flags(cmd, name):
    """OLD ``frameworks.serve_cmd_flags``: the deployed flags of a capture-server command."""
    cmd = list(cmd or [])
    if name == "vllm":
        return cmd[3:]
    if "--model-path" in cmd:
        i = cmd.index("--model-path")
        return cmd[i + 2:]
    return cmd


def regime_of(task, meta, steps):
    """``meta.regime`` (+ ``engine``) as OLD ``_base_meta`` built it from the capture serve command."""
    reg0 = meta.get("regime") or {}
    fw_name = reg0.get("framework") or (meta.get("framework") or {}).get("name") or "vllm"
    serve, env = list(reg0.get("serve_flags") or []), dict(reg0.get("env") or {})
    model, tp = meta["model_path"], int(meta["tp"])
    maxlen = prefix_maxlen(meta, steps)
    hooks = os.path.join(task, "hooks")
    if fw_name == "sglang":
        FW = _load("_dm_fw_sglang", os.path.join(hooks, "fw_sglang.py"))
        cmd = FW.sglang_serve_command(model, tp, 0, serve, maxlen, python=sys.executable)
        engine, unknown = FW.sglang_engine_kwargs(serve_cmd_flags(cmd, "sglang"), model)
        if unknown:
            raise SystemExit(f"DEPLOY_META: REFUSED the installed SGLang parser does not know {unknown}")
        regime = FW.sglang_deployed_regime(serve, env, model, tp)
    else:
        FW = _load("_dm_fw_vllm", os.path.join(hooks, "fw_vllm.py"))
        cmd = FW.serve_command(model, tp, 0, serve, maxlen, text_only=FW.is_multimodal(model))
        engine = FW.engine_kwargs(serve_cmd_flags(cmd, "vllm"), model)
        regime = FW.deployed_regime(serve, env, model, tp)
    regime["engine"] = engine
    return fw_name, regime, cmd, maxlen


def _git_head(path):
    try:
        r = subprocess.run(["git", "-c", "safe.directory=*", "-C", path, "rev-parse", "HEAD"], capture_output=True,
                           text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    out = r.stdout.strip()
    return out if r.returncode == 0 and len(out) >= 7 else ""


def _dist_version(dist):
    try:
        from importlib import metadata
        return metadata.version(dist)
    except Exception:  # noqa: BLE001
        return None


def _package_dir(module):
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        return None
    locs = list(spec.submodule_search_locations or []) if spec is not None else []
    return os.path.abspath(locs[0]) if locs else None


def installed_packages(names=FREEZE_PACKAGES):
    """OLD ``frameworks.installed_packages``: ``{pkg: {dist, version, commit}}`` (commit: the git HEAD of an in-tree
    source checkout, else '')."""
    out = {}
    for pkg in names:
        for dist in PACKAGES.get(pkg, ()):
            v = _dist_version(dist)
            if v:
                d = _package_dir(pkg)
                parent = os.path.dirname(d) if d else None
                commit = _git_head(parent) if parent and os.path.exists(os.path.join(parent, ".git")) else ""
                out[pkg] = {"dist": dist, "version": v, "commit": commit}
                break
    return out


def framework_record(name, image_digest="", src=None):
    ver = next((v for v in (_dist_version(d) for d in DIST.get(name, (name,))) if v), None)
    if not ver:
        raise SystemExit(f"DEPLOY_META: REFUSED {name} is not installed here: run this inside the framework container")
    m = re.search(r"\+g([0-9a-f]{7,})", ver)
    src = src or _package_dir(name)
    head = _git_head(src) if src else ""
    rec = {"name": name, "commit": m.group(1) if m else head, "src_commit": head, "image_digest": image_digest,
           "version": ver}
    if m and head and not (head.startswith(m.group(1)) or m.group(1).startswith(head)):
        rec["note"] = (f"framework_src is at {head[:12]} but the installed {name} is {m.group(1)}: read the source at "
                       "the installed commit")
    rec["packages"] = installed_packages()
    return rec


def gfx_of():
    """The GPU arch from the KFD topology (``gfx_target_version`` 90402 -> gfx942; no GPU context), else rocminfo."""
    base = "/sys/class/kfd/kfd/topology/nodes"
    vals = set()
    try:
        for n in os.listdir(base):
            try:
                with open(os.path.join(base, n, "properties")) as fh:
                    for ln in fh:
                        if ln.startswith("gfx_target_version") and ln.split()[-1] != "0":
                            vals.add(int(ln.split()[-1]))
            except OSError:
                continue
    except OSError:
        pass
    if len(vals) == 1:
        g = vals.pop()
        return f"gfx{g // 10000}{(g // 100) % 100:x}{g % 100:x}"
    try:
        txt = subprocess.run(["rocminfo"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        txt = ""
    names = sorted(set(re.findall(r"Name:\s+(gfx[0-9a-f]+)\b", txt)))
    return names[0] if len(names) == 1 else ""


# ---------------------------------------------------------------------------------------------------------------
# SGLang DeepSeek-V4 (MKUT8 T05): what OLD _base_meta wrote for a task on the DSv4 harness. Every other task: nothing
# loaded, meta unchanged.
# ---------------------------------------------------------------------------------------------------------------
SGL_DSV4_HARNESS = "cases_sglang_dsv4_mt"     # == hooks/sgl_dsv4.HARNESS / META_KEY (a test pins them)
SGL_DSV4_META_KEY = "sgl_dsv4"
# from: kernel_workflow/layer/scripts/freeze_layer.py:SGL_DSV4_POOL_PARALLEL:1894 @044c6464 (meta.pool_parallel of an
# SGLang DSv4 task: how many TP pools verify / the harness set up at once; MK_POOL_PARALLEL still wins)
SGL_DSV4_POOL_PARALLEL = 2
SGL_DSV4_PROBE = ("hooks/prefix_live_sglang_r1.py", "hooks/prefix_live_sglang_dsv4.py")    # r1 task, else
SGL_DSV4_APPLY_PIN = [True]     # --no-env-pin sets it False (build() keeps its signature)


# from: kernel_workflow/layer/scripts/freeze_layer.py:_declares_sgl_dsv4:462 @044c6464
def _declares_sgl_dsv4(meta):
    """The meta names the SGLang DeepSeek-V4 harness or carries its block (== sgl_dsv4.declared; not loaded)."""
    m = meta if isinstance(meta, dict) else {}
    return m.get("layer_harness") == SGL_DSV4_HARNESS or SGL_DSV4_META_KEY in m


# new: MKUT8 T05 (OLD freeze_layer._model_config:421, None-safe)
def _model_config(model):
    """OLD ``freeze_layer._model_config``: ``<model>/config.json`` with its ``text_config`` merged in."""
    cfg = (_json(os.path.join(model, "config.json"), {}) or {}) if model else {}
    return dict(cfg, **(cfg.get("text_config") or {}))


def sgl_dsv4_unpin(meta, spec):
    """Before the regime is rebuilt: drop an earlier run's env pin from ``meta.regime.env`` (and
    ``meta.native_envs.reference``) unless the deploy env (``freeze_spec.env``) sets the name itself, so a re-run
    starts from the deploy env as OLD ``_base_meta`` did (it rebuilt the regime from the spec, then pinned)."""
    blk = meta.get(SGL_DSV4_META_KEY)
    pin = ((blk.get("env_pin") or {}).get("env") or {}) if isinstance(blk, dict) else {}
    deploy = spec.get("env") if isinstance(spec.get("env"), dict) else {}
    for env in (((meta.get("regime") or {}).get("env")), ((meta.get("native_envs") or {}).get("reference"))):
        if isinstance(env, dict):
            for k in pin:
                if k in deploy:
                    env[k] = deploy[k]
                else:
                    env.pop(k, None)


# from: kernel_workflow/layer/scripts/freeze_layer.py:Freeze._base_meta:2777 @044c6464 cut: the DSv4 block only
# (meta.sgl_dsv4 = sgl_dsv4.meta_block(config.json, gfx), _sgl_dsv4_apply_env_pin:2843, pool_parallel) from the task's
# hooks/sgl_dsv4.py; + sgl_dsv4.meta_problems (OLD refused gfx95x / ratio at scaffold / capture)
def sgl_dsv4_meta(task, meta, fw_name, env_pin=True):
    """``meta`` with the DSv4 keys of a task whose meta declares the DSv4 harness (else unchanged, ``[]``):
    ``meta.sgl_dsv4`` (schema, model type, per-layer compress ratio, KV byte format, gfx), the env pin of
    ``facts/sgl_dsv4_env_pin.json`` applied (``sgl_dsv4.apply_env_pin``: ``meta.regime.env`` + ``meta.sgl_dsv4.env_pin``;
    no fact or ``env_pin`` False: no pin, a note says how to probe it), ``meta.pool_parallel``. Returns the notes;
    SystemExit (REFUSED) on a malformed block / pin."""
    if not _declares_sgl_dsv4(meta):
        return []
    if fw_name != "sglang":
        raise SystemExit(f"DEPLOY_META: REFUSED meta declares the {SGL_DSV4_HARNESS} harness on {fw_name!r}")
    path = os.path.join(task, "hooks", "sgl_dsv4.py")
    if not os.path.isfile(path):
        raise SystemExit(f"DEPLOY_META: REFUSED {path} missing (run python3 -B layer/tools/vendor_hooks.py --fw sglang "
                         f"--task {task} --proven: DSv4 is not in the tree)")
    D = _load("_dm_sgl_dsv4", path)
    meta.pop("pool_parallel", None)
    meta[D.META_KEY] = D.meta_block(_model_config(meta.get("model_path")), gfx=meta.get("gfx", ""))
    if meta.get("layer_harness") != D.HARNESS:
        meta["layer_harness"] = D.HARNESS
    bad = D.meta_problems(meta)
    if bad:
        raise SystemExit(f"DEPLOY_META: REFUSED meta.{D.META_KEY}: {bad}")
    notes = []
    fact_path = os.path.join(task, "facts", D.ENV_PIN_FACT)
    fact = _json(fact_path) if env_pin else None
    if fact is not None:
        try:
            D.apply_env_pin(meta, fact)
        except ValueError as exc:
            raise SystemExit(f"DEPLOY_META: REFUSED SGLang DSv4 env pin: {exc}") from exc
        if isinstance(meta.get("native_envs"), dict):     # OLD native_envs_block took the pinned regime env
            meta["native_envs"]["reference"] = dict(meta["regime"]["env"])
    else:
        probe = SGL_DSV4_PROBE[0] if isinstance(meta.get("sgl_fix"), dict) else SGL_DSV4_PROBE[1]
        notes.append(f"meta.{D.META_KEY}.env_pin not set (facts/{D.ENV_PIN_FACT} "
                     f"{'ignored: --no-env-pin' if not env_pin else 'missing'}): probe SGLang's resolution in the "
                     f"container under the TP lease (bash $GPU_LOCK group:<ids> -- python3 -B <task>/{probe} "
                     "resolve-env --task <task>; it refuses a meta that already carries a pin: --no-env-pin first), "
                     "then re-run deploy_meta.py; every rebind leg fails closed without the pin "
                     "(cases_sglang_dsv4_mt.pre_resolve)")
    meta["pool_parallel"] = SGL_DSV4_POOL_PARALLEL
    return notes


def declarations(task, meta, fw_name):
    """``({key: value}, [notes])`` of the guard / r1 / prefix top-k declarations the shim's blocks imply."""
    try:
        with open(os.path.join(task, "layer_hooks.py")) as fh:
            shim = fh.read()
    except OSError:
        shim = ""
    out = {}
    harness = meta.get("layer_harness") or "cases_vllm"
    if fw_name == "vllm" and harness in EXC_GUARD_MODULES and MARKERS["forward_exc_guard"] in shim:
        out["forward_exc_guard"] = 1
    if fw_name == "vllm" and MARKERS["quant_scheme_guard"] in shim:
        out["quant_scheme_guard"] = QSG_VERSION
    if fw_name == "vllm" and MARKERS["prefix_topk"] in shim \
            and not re.search(r"^PREFIX_TOPK\s*=\s*False\b", shim, re.M):     # MKUT8 T16n: the block is gated
        out["prefix_topk"] = dict(PTK_META)
    if fw_name == "sglang" and MARKERS["sgl_fix"] in shim:
        r1 = _load("_dm_cases_sglang_r1", os.path.join(task, "hooks", "cases_sglang_r1.py"))
        prev = meta.get("sgl_fix") if isinstance(meta.get("sgl_fix"), dict) else {}
        out["sgl_fix"] = r1.meta_block(layer_only_pools=prev.get("layer_only_pools") is True)
    notes = [f"meta.{k} removed: layer_hooks.py does not carry its block" for k in MARKERS
             if k in meta and k not in out]
    return out, notes


# from: kernel_workflow/layer/scripts/freeze_layer.py:Freeze._base_meta:2740 @044c6464 cut: only its tv1 line (2792:
# meta.vllm_tv = cases_vllm_tv.meta_block() for a task that vendored the generation; here: layer_hooks.py carries the
# prelude) + verify_spec:2072's cases_vllm_tv.init_problems refusal (OLD init; here before the capture, in the container)
def vllm_tv_declaration(task, meta, fw_name):
    """``(block or None, [notes])``: ``meta.vllm_tv`` of a vLLM task whose layer_hooks.py installs the tv1 generation
    (``VLLM_TV_MARKERS``), the plan_controls keys of an earlier block kept; None for every other task. SystemExit
    (REFUSED) on ``hooks/cases_vllm_tv.init_problems`` or on the registry's ``problems`` of the resulting meta."""
    try:
        with open(os.path.join(task, "layer_hooks.py")) as fh:
            shim = fh.read()
    except OSError:
        shim = ""
    if fw_name != "vllm" or not all(m in shim for m in VLLM_TV_MARKERS):
        return None, []
    R = _load("_dm_cases_vllm_tv", os.path.join(task, "hooks", "cases_vllm_tv.py"))
    reg = meta.get("regime") or {}
    mt = meta.get("mt") if isinstance(meta.get("mt"), dict) else {}
    q = (mt.get("verify") or {}).get("q_per_req")
    # MKGEN T26: the registry's offline probes run ``python -c`` (cwd first on sys.path): from a cwd holding the task
    # (its unittest.py shadows the stdlib's) the vLLM probe fell back to config.json silently; run them from a neutral
    # cwd so the result does not depend on where the tool is started
    here = os.getcwd()
    os.chdir(tempfile.gettempdir())
    try:
        why = R.init_problems(meta.get("model_path"), list(reg.get("serve_flags") or []), dict(reg.get("env") or {}),
                              list(mt.get("phases") or []), q)
    finally:
        os.chdir(here)
    if why:
        raise SystemExit(f"DEPLOY_META: REFUSED {why[0]}")
    notes = [n for n in (R.LAST_PROBE_NOTE, R.LAST_SPEC_NOTE) if n]
    prev = meta.get(R.META_KEY) if isinstance(meta.get(R.META_KEY), dict) else {}
    block = R.meta_block()
    # from: OLD efb9aa57 kernel_workflow/layer/scripts/freeze_layer.py:Driver._base_meta:2794 (MKSYNC): a hybrid model's
    # task declares the hybrid verify generation (meta.vllm_tv.hybrid = cases_vllm_tv.hybrid_block; registries before
    # efb9aa57 have none); its probes run from the neutral cwd too
    hb_fn = getattr(R, "hybrid_block", None)
    if hb_fn is not None:
        os.chdir(tempfile.gettempdir())
        try:
            hb = hb_fn(meta.get("model_path"))
        finally:
            os.chdir(here)
        if hb is not None:
            block[R.META_HYBRID] = hb
    block.update({k: prev[k] for k in (R.META_NOT_APPLICABLE, R.META_TEMPLATE_SHA, R.META_VARIANT) if k in prev})
    bad = R.problems(dict(meta, **{R.META_KEY: block}), task)
    if bad:
        raise SystemExit(f"DEPLOY_META: REFUSED meta.{R.META_KEY}: {bad}")
    return block, notes


def build(task, image_digest="", gfx="", framework_src=None):
    task = os.path.abspath(task)
    meta = _json(os.path.join(task, "meta.json"))
    spec = _json(os.path.join(task, "freeze_spec.json"), {}) or {}
    if not isinstance(meta, dict):
        raise SystemExit(f"DEPLOY_META: REFUSED {task}/meta.json missing (run mkut.py scaffold first)")
    steps = int(spec.get("steps") or 8)
    if _declares_sgl_dsv4(meta):
        sgl_dsv4_unpin(meta, spec)
    fw_name, regime, cmd, maxlen = regime_of(task, meta, steps)
    cm_notes = []
    cmax = context_max(task, dict(meta, _freeze_spec=spec,
                                  regime=dict(meta.get("regime") or {}, serve_flags=regime.get("serve_flags")
                                              or (meta.get("regime") or {}).get("serve_flags"))),
                       fw_name, steps, cm_notes)
    if isinstance(meta.get("native_envs"), dict) and meta["native_envs"].get("reference") != regime["env"]:
        raise SystemExit("DEPLOY_META: REFUSED meta.native_envs.reference != meta.regime.env")
    meta["regime"] = regime
    meta["framework"] = framework_record(fw_name, image_digest or os.environ.get("IMAGE_DIGEST", ""), framework_src)
    meta["gfx"] = gfx or gfx_of()
    caps = meta.get("capabilities") if isinstance(meta.get("capabilities"), dict) else {}
    mr = caps.get("multi_rank") if isinstance(caps.get("multi_rank"), dict) else {}
    meta["capabilities"] = dict(caps, multi_rank=dict(mr, world_size=int(meta["tp"])))
    decl, notes = declarations(task, meta, fw_name)
    for k in MARKERS:
        meta.pop(k, None)
    meta.update(decl)
    tv, tv_notes = vllm_tv_declaration(task, meta, fw_name)     # vLLM target_verify tv1 (only such tasks)
    if tv is not None:
        meta[VLLM_TV_KEY] = decl[VLLM_TV_KEY] = tv
    elif meta.pop(VLLM_TV_KEY, None) is not None:
        tv_notes.append(f"meta.{VLLM_TV_KEY} removed: layer_hooks.py does not install cases_vllm_tv")
    notes += tv_notes + cm_notes
    if not meta["framework"]["image_digest"]:
        notes.append("meta.framework.image_digest empty: pass --image-digest (docker inspect --format "
                     "'{{.Image}}' <container>, on the host) or export IMAGE_DIGEST")
    if not meta["gfx"]:
        notes.append("meta.gfx empty: pass --gfx")
    notes += sgl_dsv4_meta(task, meta, fw_name, env_pin=SGL_DSV4_APPLY_PIN[0])     # SGLang DSv4 only (OLD _base_meta)
    summary = {"regime.engine": regime["engine"], "prefix_maxlen": maxlen, "context_max": cmax,
               "capture_cmd": [("<model>" if x == meta["model_path"] else x) for x in cmd],
               "framework": {k: meta["framework"][k] for k in ("name", "version", "commit", "image_digest")},
               "gfx": meta["gfx"], "declared": decl, "notes": notes}
    if SGL_DSV4_META_KEY in meta:
        summary["sgl_dsv4"] = {"env_pin": meta[SGL_DSV4_META_KEY].get("env_pin"),
                               "pool_parallel": meta.get("pool_parallel")}
    return meta, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--image-digest", default="")
    ap.add_argument("--gfx", default="")
    ap.add_argument("--framework-src", default=None, help="the framework source checkout (default: the package dir)")
    ap.add_argument("--print", action="store_true", help="print the meta, write nothing")
    ap.add_argument("--no-env-pin", action="store_true",
                    help="SGLang DSv4: write the meta without the env pin (before re-running the resolve-env probe)")
    a = ap.parse_args(argv)
    SGL_DSV4_APPLY_PIN[0] = not a.no_env_pin
    meta, summary = build(a.task, a.image_digest, a.gfx, a.framework_src)
    if a.print:
        print(json.dumps(meta, indent=1))
    else:
        p = os.path.join(os.path.abspath(a.task), "meta.json")
        with open(p + ".tmp", "w") as fh:
            json.dump(meta, fh, indent=1)
        os.replace(p + ".tmp", p)
    print("DEPLOY_META: " + json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
