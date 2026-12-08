"""The freeze regime and the deployment regime of a layer task (stdlib only).

A layer task is frozen under a *freeze regime* (``freeze_spec.json`` ``serve_flags`` / ``env``, parsed into
``meta.regime``): the native layer is the oracle and the timing denominator, so it must be run-to-run deterministic
(``BASELINE_NOISE`` well below tol). The model is *deployed* under the *deployment regime* (``freeze_spec.json``
``deploy_regime`` = ``{"serve_flags": [...], "env": {...}}``, copied to ``meta.deploy_regime`` and to the handback's
``handback.json``): the land / serving A/B runs the installed kernel there. Without an override both are the same.

Overrides (applied in order, each recorded in ``freeze_spec.json`` ``freeze_overrides``):

  1. the KF pack's ``meta.regime.freeze_overrides`` (from-kf),
  2. ``--deterministic``: the entry of ``knowledge/deterministic_regimes.json`` for (framework, architecture, gfx),
  3. the explicit flags (from-kf ``--env K=V`` / ``--drop-env K`` / ``--drop-flag FLAG`` / ``--serve-flag FLAG[=V]``).

One override = ``{"env": {K: V}, "drop_env": [K], "drop_flags": [FLAG], "serve_flags": ["FLAG" | "FLAG=VALUE"]}``
(every key optional): env set / replaced, env keys removed, serve flags removed together with their value, serve flags
added or replaced (``FLAG=VALUE`` replaces every ``FLAG V`` / ``FLAG=V`` already there; a bare ``FLAG`` is added once;
adding ``--no-X`` removes ``--X`` and the other way round, argparse BooleanOptionalAction pairs).

``noise_hint`` is the ``BASELINE_NOISE_HINT:`` line of a smoke that failed on the native layer's own noise.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.path.join(os.path.dirname(HERE), "knowledge", "deterministic_regimes.json")
TABLE_SCHEMA = "mk_deterministic_regimes/1"
OVERRIDE_KEYS = ("env", "drop_env", "drop_flags", "serve_flags")
_NUM = re.compile(r"^-\d")


class RegimeError(ValueError):
    pass


# ---------------------------------------------------------------------------
# serve flags
# ---------------------------------------------------------------------------

def _name(tok):
    return tok.split("=", 1)[0] if tok.startswith("--") else tok


def _takes_value(flags, i):
    """``flags[i]`` (a ``--flag`` without ``=``) is followed by its value."""
    return i + 1 < len(flags) and (not flags[i + 1].startswith("-") or bool(_NUM.match(flags[i + 1])))


def _inverse(name):
    if not name.startswith("--"):
        return None
    return "--" + name[5:] if name.startswith("--no-") else "--no-" + name[2:]


def drop_flag(flags, flag):
    """``flags`` without every occurrence of ``flag`` (``FLAG``, ``FLAG=V``, ``FLAG V``)."""
    name, out, i = _name(flag), [], 0
    flags = list(flags)
    while i < len(flags):
        tok = flags[i]
        if _name(tok) == name:
            i += 1 if "=" in tok or not _takes_value(flags, i) else 2
            continue
        out.append(tok)
        i += 1
    return out


def has_flag(flags, flag):
    name = _name(flag)
    return any(_name(t) == name for t in flags)


def flag_value(flags, flag):
    """The last value given to ``flag`` (None when absent, True when it is a bare switch)."""
    name, val = _name(flag), None
    flags = list(flags)
    for i, tok in enumerate(flags):
        if _name(tok) != name:
            continue
        if "=" in tok:
            val = tok.split("=", 1)[1]
        elif _takes_value(flags, i):
            val = flags[i + 1]
        else:
            val = True
    return val


def set_flag(flags, spec):
    """``flags`` with ``spec`` (``FLAG`` or ``FLAG=VALUE``) applied: ``FLAG=VALUE`` replaces the flag's first occurrence
    in place (as ``FLAG VALUE``; later occurrences removed) or is appended; a bare ``FLAG`` is appended when absent. The
    BooleanOptionalAction inverse (``--no-X`` / ``--X``) is removed."""
    if not spec.startswith("-"):
        raise RegimeError(f"serve flag {spec!r} does not start with '-'")
    name, sep, value = spec.partition("=")
    new = [name, value] if sep else [name]
    flags = list(flags)
    inv = _inverse(name)
    if inv:
        flags = drop_flag(flags, inv)
    if not sep:
        return flags if has_flag(flags, name) else flags + new
    out, i, done = [], 0, False
    while i < len(flags):
        tok = flags[i]
        if _name(tok) == name:
            if not done:
                out += new
                done = True
            i += 1 if "=" in tok or not _takes_value(flags, i) else 2
            continue
        out.append(tok)
        i += 1
    return out if done else out + new


# ---------------------------------------------------------------------------
# overrides
# ---------------------------------------------------------------------------

def check_override(ov, where):
    """``ov`` normalized (``{env: {str: str}, drop_env: [str], drop_flags: [str], serve_flags: [str]}``, only the
    keys it has); RegimeError naming ``where`` for another shape."""
    if not isinstance(ov, dict):
        raise RegimeError(f"{where}: an override is an object {{env, drop_env, drop_flags, serve_flags}}, got "
                          f"{type(ov).__name__}")
    bad = sorted(set(ov) - set(OVERRIDE_KEYS) - {"source", "key", "verified", "evidence"})
    if bad:
        raise RegimeError(f"{where}: unknown keys {bad} (an override has {list(OVERRIDE_KEYS)})")
    out = {}
    if ov.get("env") is not None:
        if not isinstance(ov["env"], dict):
            raise RegimeError(f"{where}.env is not an object")
        out["env"] = {str(k): str(v) for k, v in ov["env"].items()}
    for k in ("drop_env", "drop_flags", "serve_flags"):
        v = ov.get(k)
        if v is None:
            continue
        if isinstance(v, str):
            v = [v]
        if not isinstance(v, list) or not all(isinstance(x, str) and x for x in v):
            raise RegimeError(f"{where}.{k} is not a list of strings")
        out[k] = list(v)
    for f in out.get("drop_flags", []) + out.get("serve_flags", []):
        if not f.startswith("-"):
            raise RegimeError(f"{where}: serve flag {f!r} does not start with '-'")
    return out


def apply_override(serve_flags, env, ov):
    """``(serve_flags, env)`` with the override ``ov`` applied: drop_env, env, drop_flags, serve_flags."""
    flags, env = list(serve_flags), dict(env)
    for k in ov.get("drop_env") or []:
        env.pop(k, None)
    env.update(ov.get("env") or {})
    for f in ov.get("drop_flags") or []:
        flags = drop_flag(flags, f)
    for f in ov.get("serve_flags") or []:
        flags = set_flag(flags, f)
    return flags, env


def compose(serve_flags, env, overrides):
    """``(freeze serve_flags, freeze env, applied)``: ``overrides`` (``[(source, override)]``, in order) applied to the
    deployment regime; ``applied`` = the non-empty ones as recorded in ``freeze_spec.json`` ``freeze_overrides``
    (``{"source": ..., <override keys>, + key / verified / evidence of a table entry}``)."""
    flags, env, applied = list(serve_flags), dict(env), []
    for source, ov in overrides:
        norm = check_override(ov, source)
        if not any(norm.values()):
            continue
        flags, env = apply_override(flags, env, norm)
        rec = {"source": source}
        rec.update({k: ov[k] for k in ("key", "verified", "evidence") if k in ov})
        rec.update(norm)
        applied.append(rec)
    return flags, env, applied


def cli_override(env_items=(), drop_env=(), drop_flags=(), serve_flags=()):
    """The override of the explicit flags (``--env K=V`` ...)."""
    env = {}
    for it in env_items or []:
        k, sep, v = it.partition("=")
        if not sep or not k:
            raise RegimeError(f"--env wants K=V, got {it!r}")
        env[k] = v
    ov = {"env": env, "drop_env": list(drop_env or []), "drop_flags": list(drop_flags or []),
          "serve_flags": list(serve_flags or [])}
    return {k: v for k, v in ov.items() if v}


def regime_record(serve_flags, env):
    return {"serve_flags": list(serve_flags), "env": {str(k): str(v) for k, v in (env or {}).items()}}


def check_regime(reg, where):
    if not isinstance(reg, dict) or not isinstance(reg.get("serve_flags"), list) \
            or not isinstance(reg.get("env", {}), dict):
        raise RegimeError(f"{where}: a regime is {{\"serve_flags\": [...], \"env\": {{...}}}}")
    return regime_record([str(x) for x in reg["serve_flags"]], reg.get("env") or {})


# ---------------------------------------------------------------------------
# the known deterministic regimes
# ---------------------------------------------------------------------------

def load_table(path=None):
    path = path or TABLE
    try:
        with open(path) as fh:
            t = json.load(fh)
    except (OSError, ValueError) as exc:
        raise RegimeError(f"deterministic regime table {path}: {exc}")
    if not isinstance(t, dict) or t.get("schema") != TABLE_SCHEMA or not isinstance(t.get("regimes"), list):
        raise RegimeError(f"deterministic regime table {path}: schema is not {TABLE_SCHEMA}")
    return t["regimes"]


def model_architecture(model):
    """``architectures[0]`` of ``<model>/config.json`` ('' when unreadable)."""
    try:
        with open(os.path.join(model, "config.json")) as fh:
            cfg = json.load(fh)
    except (OSError, ValueError):
        return ""
    archs = cfg.get("architectures") if isinstance(cfg, dict) else None
    return str(archs[0]) if isinstance(archs, list) and archs else ""


def _match(pat, value):
    pats = pat if isinstance(pat, list) else [pat]
    return any(p == "*" or (value and fnmatch.fnmatchcase(value, p)) for p in pats)


def _specificity(e):
    gfx = e.get("gfx") if isinstance(e.get("gfx"), list) else [e.get("gfx")]
    return (e.get("architecture") not in (None, "*"), any("*" not in str(g) for g in gfx if g), bool(e.get("verified")))


def normalize_gfx(gfx):
    """The bare gfx name of a target (``gfx942:sramecc+:xnack-`` -> ``gfx942``; '' stays '')."""
    return str(gfx or "").split(":", 1)[0].strip().lower()


def plan_gfx(task):
    """(gfx, where): ``device.gfx`` of the run's ``plan_draft.json`` (``freeze_plan.py`` writes it; the task is
    ``<eval_dir>/layers/<task>``), normalized; ('', '') when there is none. Reads a file only (no GPU)."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(task))), "plan_draft.json")
    try:
        with open(path) as fh:
            d = json.load(fh)
    except (OSError, ValueError):
        return "", ""
    g = normalize_gfx(((d.get("device") or {}) if isinstance(d, dict) else {}).get("gfx"))
    return (g, path) if g else ("", "")


def lookup(framework, architecture, gfx, table=None):
    """The best entry for (framework, architecture, gfx), or None. RegimeError when gfx is unknown and only gfx-bound
    entries would match (pass ``--gfx``). ``gfx`` may carry target features (``gfx942:sramecc+:xnack-``)."""
    regimes = load_table() if table is None else table
    gfx = normalize_gfx(gfx)
    fw = str(framework or "vllm").lower()
    cands = [e for e in regimes if isinstance(e, dict) and str(e.get("framework", "*")).lower() in (fw, "*")
             and _match(e.get("architecture", "*"), architecture)]
    if not gfx and any(e.get("gfx") not in (None, "*", ["*"]) for e in cands):
        raise RegimeError("--deterministic: the device gfx is unknown (pass --gfx, run freeze_plan.py first so "
                          "<eval_dir>/plan_draft.json records device.gfx, or a KF pack with meta.gfx): the known "
                          "deterministic regimes are per gfx")
    cands = [e for e in cands if _match(e.get("gfx", "*"), gfx)]
    if not cands:
        return None
    return max(cands, key=_specificity)


def deterministic_override(framework, architecture, gfx, table=None):
    """The ``--deterministic`` override (a table entry, its key / verified / evidence kept for the record);
    RegimeError when no entry is known."""
    e = lookup(framework, architecture, gfx, table)
    if e is None:
        raise RegimeError(f"--deterministic: no known deterministic freeze regime for framework {framework!r}, "
                          f"architecture {architecture!r}, gfx {gfx!r} (knowledge/deterministic_regimes.json): set it "
                          "with --env / --drop-flag / --serve-flag instead")
    ov = {k: e[k] for k in OVERRIDE_KEYS if k in e}
    ov.update(key=e.get("key"), verified=bool(e.get("verified")), evidence=e.get("evidence", ""))
    return ov


# ---------------------------------------------------------------------------
# BASELINE_NOISE remediation
# ---------------------------------------------------------------------------

HINT_PREFIX = "BASELINE_NOISE_HINT:"


def _env_off(env, key):
    """The AITER sub-switch ``key`` is off: set to 0, or the whole of AITER is off / not enabled."""
    v = str(env.get(key, "")).strip().lower()
    top = str(env.get("VLLM_ROCM_USE_AITER", "")).strip().lower()
    return v in ("0", "false") or top in ("", "0", "false")


def noise_remedies(serve_flags, env, framework="vllm"):
    """The deterministic-regime steps the freeze regime has not applied yet, in the order to try them (user order: AITER
    MoE off first, then AITER linear, then prefix caching): ``[{"what", "env" | "serve_flag"}]``. vLLM only."""
    env = {str(k): str(v) for k, v in (env or {}).items()}
    flags = list(serve_flags or [])
    if str(framework or "vllm").lower() != "vllm":
        return []
    out = []
    if not _env_off(env, "VLLM_ROCM_USE_AITER_MOE"):
        out.append({"what": "VLLM_ROCM_USE_AITER_MOE=0", "env": {"VLLM_ROCM_USE_AITER_MOE": "0",
                                                                "MK_SORTED_MOE_TOPK": "1"}})
    elif env.get("MK_SORTED_MOE_TOPK") != "1":
        out.append({"what": "MK_SORTED_MOE_TOPK=1", "env": {"MK_SORTED_MOE_TOPK": "1"}})
    if not _env_off(env, "VLLM_ROCM_USE_AITER_LINEAR"):
        out.append({"what": "VLLM_ROCM_USE_AITER_LINEAR=0", "env": {"VLLM_ROCM_USE_AITER_LINEAR": "0"}})
    last_on = max([i for i, t in enumerate(flags) if _name(t) == "--enable-prefix-caching"] or [-1])
    last_off = max([i for i, t in enumerate(flags) if _name(t) == "--no-enable-prefix-caching"] or [-1])
    if last_off < 0 or last_on > last_off:
        out.append({"what": "--no-enable-prefix-caching", "serve_flag": "--no-enable-prefix-caching"})
    if out and out[0]["what"] == "VLLM_ROCM_USE_AITER_MOE=0":
        out[0]["what"] = "VLLM_ROCM_USE_AITER_MOE=0 (with MK_SORTED_MOE_TOPK=1)"
    return out


def noise_hint(serve_flags, env, framework="vllm"):
    """The one ``BASELINE_NOISE_HINT:`` line (no newline) for a smoke whose native layer is too noisy."""
    rem = noise_remedies(serve_flags, env, framework)
    tail = ("rerun freeze_plan.py from-kf / freeze_layer.py init with the change (never edit freeze_spec.json), then "
            "freeze_layer.py run --from capture; the deployment regime stays in deploy_regime")
    if str(framework or "vllm").lower() != "vllm":
        return (f"{HINT_PREFIX} the native {framework} layer is run-to-run nondeterministic under the freeze regime: turn "
                f"off atomically accumulating backends (AITER MoE / linear) and prefix caching for the freeze; {tail}")
    if not rem:
        return (f"{HINT_PREFIX} the freeze regime already has AITER MoE / linear and prefix caching off: the "
                "nondeterminism is elsewhere (docs/framework_versions.md known issues; a rank-order all-reduce, an "
                "unsorted top-k)")
    steps = "; ".join(f"{i}) {r['what']}" for i, r in enumerate(rem, 1))
    return (f"{HINT_PREFIX} the native layer is run-to-run nondeterministic under the freeze regime; try, in this "
            f"order, one at a time and record each BASELINE_NOISE: {steps} (or all at once: from-kf / init "
            f"--deterministic); {tail}")
