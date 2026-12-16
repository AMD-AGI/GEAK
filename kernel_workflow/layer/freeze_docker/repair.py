"""Repair selection: from the primary failure signature, the attempt history and the current config, the next
step: a config-level change (new config + ``freeze_layer run --from STEP``), a retry, a code-level repair, or
giving up. Pure logic (no processes), so every rule is unit-tested.

Caps: ``Signature.max_attempts`` repairs per signature; past it the signature escalates (``escalate``:
``code_repair`` or ``give_up``); code repairs are capped per signature by ``max_code_repairs``. The total number of
attempts is the driver's cap.
"""

from __future__ import annotations

import json

from . import flags as F
from .config import STEPS, FreezeConfig, Unsupported, step_index  # noqa: F401  (re-exported for callers)
from .signatures import synth_ref_limit


class Repair:
    def __init__(self, level, action, signature, detail="", config=None, from_step=None, phases=None,
                 reason="", rung=None, backoff_s=0, escalated=False):
        self.level = level            # config | retry | code | prefix (needs the inference phase) | none
        self.action = action
        self.signature = signature
        self.detail = detail
        self.config = config
        self.from_step = from_step
        self.phases = phases          # None = spec + run + verify
        self.reason = reason
        self.rung = rung
        self.backoff_s = backoff_s
        self.escalated = escalated

    def as_dict(self):
        d = {"level": self.level, "action": self.action, "signature": self.signature, "detail": self.detail,
             "from_step": self.from_step, "phases": self.phases, "reason": self.reason, "escalated": self.escalated}
        if self.rung:
            d["rung"] = self.rung
        if self.backoff_s:
            d["backoff_s"] = self.backoff_s
        return d


class Planner:
    def __init__(self, table, max_code_repairs=2, code_repair_available=True):
        self.table = table
        self.max_code_repairs = max_code_repairs
        self.code_repair_available = code_repair_available
        self.config_repairs = {}      # signature id -> config / retry repairs done
        self.code_repairs = {}        # signature id -> code repairs done

    def count(self, sid):
        return self.config_repairs.get(sid, 0)

    def note(self, repair):
        """Count a repair that was actually carried out."""
        if repair.level in ("config", "retry", "prefix"):
            self.config_repairs[repair.signature] = self.config_repairs.get(repair.signature, 0) + 1
        elif repair.level == "code":
            self.code_repairs[repair.signature] = self.code_repairs.get(repair.signature, 0) + 1

    # -- entry --------------------------------------------------------------------------------------

    def decide(self, sig, text, cfg, ctx):
        """``Repair`` for primary signature ``sig`` with evidence ``text``. ``ctx``: ``failed_phase``,
        ``failed_step``, ``spec`` (this attempt's freeze_spec.json or None), ``noise`` (BASELINE_NOISE), ``is_moe``,
        ``caps`` (HarnessCaps)."""
        act = sig.action.get("type")
        if act == "give_up":
            return Repair("none", "give_up", sig.id, sig.action.get("hint", ""), reason=sig.description)
        if act == "code_repair":
            return self.code(sig, "harness defect")
        if self.count(sig.id) >= sig.max_attempts:
            return self.escalate(sig, f"{sig.id}: {self.count(sig.id)} repair(s) done (cap {sig.max_attempts})")
        fn = getattr(self, f"_{act}")
        return fn(sig, text, cfg, ctx)

    def escalate(self, sig, why):
        if sig.escalate == "code_repair":
            return self.code(sig, why, escalated=True)
        return Repair("none", "give_up", sig.id, why, reason="retry cap reached", escalated=True)

    def code(self, sig, why, escalated=False):
        if not self.code_repair_available:
            return Repair("none", "give_up", sig.id, why,
                          reason="code repair needed but off (no --patch-lib match / --agent-cmd)", escalated=escalated)
        if self.code_repairs.get(sig.id, 0) >= self.max_code_repairs:
            return Repair("none", "give_up", sig.id, why,
                          reason=f"code repair cap {self.max_code_repairs} reached for {sig.id}", escalated=escalated)
        return Repair("code", "code_repair", sig.id, why, from_step="scaffold", escalated=escalated)

    @staticmethod
    def _effective(cfg, spec):
        """``(env, [serve flag lists])`` in force: the spec this attempt wrote (when any) under the config's own
        values (init: the flags handed to init; kf: the spec's flags with the config's drop / set ops)."""
        spec = spec or {}
        env = dict(spec.get("env") or {})
        env.update(cfg.env)
        ops = (cfg.drop_flags, [tuple(x) for x in cfg.set_flags])
        if cfg.source == "init":
            lists = [cfg.effective_serve_flags()] + ([spec["serve_flags"]] if spec.get("serve_flags") else [])
        else:
            lists = [F.apply_ops(spec.get("serve_flags") or [], *ops)]
        return env, lists

    # -- config-level actions -----------------------------------------------------------------------

    def _raise_synth_ref_timeout(self, sig, text, cfg, ctx):
        a = sig.action
        limit, elapsed = synth_ref_limit(text)
        cur = cfg.synth_ref_timeout
        if cur and limit is not None and abs(limit - float(cur)) > 1:
            # the harness timed out at another limit than the one configured: the knob is not wired (pre-A1)
            return self.code(sig, f"synth_ref timed out at {limit:g}s but {cur}s was configured: the harness does "
                                  "not honor MK_SYNTH_REF_TIMEOUT / --synth-ref-timeout", escalated=True)
        floor = int(a.get("default_timeout", 3600))
        base = cur or limit or floor
        factors = a.get("factors") or [2]
        factor = factors[min(self.count(sig.id), len(factors) - 1)]
        # never below the harness default: a start from a tiny limit (the B5 fault, --fault-timeout 30) must reach a
        # value a real capture can finish in on the first raise, not after a x2 / x4 ladder from 30 s
        new = int(max(float(base) * factor, floor, (elapsed or 0) * 2))
        c = cfg.copy()
        c.synth_ref_timeout = new
        phase, step = ctx.get("failed_phase"), ctx.get("failed_step")
        how = f"x{factor}" if new == int(float(base) * factor) else f"at least {floor}s / 2 x elapsed"
        detail = f"synth_ref timeout {base:g}s -> {new}s ({how}; MK_SYNTH_REF_TIMEOUT / --synth-ref-timeout)"
        if phase == "verify":
            return Repair("config", "raise_synth_ref_timeout", sig.id, detail, config=c, phases=["verify"])
        start = a.get("from_step", "capture")
        if phase == "run" and step and step_index(step) > step_index(start) and step in STEPS:
            # the timeout hit a later step (generate / smoke / controls run synth_ref too): resume there, the capture
            # stays; the run phase gets MK_SYNTH_REF_TIMEOUT, which wins over the meta value at run time (A1), so
            # neither a re-init nor a re-scaffold is needed
            return Repair("config", "raise_synth_ref_timeout", sig.id, detail + f"; resume at {step}", config=c,
                          from_step=step, phases=["run", "verify"])
        return Repair("config", "raise_synth_ref_timeout", sig.id, detail, config=c, from_step=start)

    def _infer_prefix(self, sig, text, cfg, ctx):
        # the driver runs the inference phase, then calls prefix_result()
        return Repair("prefix", "infer_prefix", sig.id, "infer the served layer prefix",
                      from_step=sig.action.get("from_step", "scaffold"))

    def prefix_result(self, sig, cfg, inferred, spec=None):
        """The config repair for an inferred prefix (``inferred`` = prefix.infer's dict)."""
        current = (spec or {}).get("prefix") or cfg.prefix or cfg.default_prefix(spec)
        got = (inferred or {}).get("prefix")
        if not got:
            return self.escalate(sig, f"prefix inference failed: {(inferred or {}).get('error') or 'no answer'}")
        if got == current:
            return self.code(sig, f"the inferred prefix {got!r} is the one in use: not a prefix problem the config "
                                  "can fix", escalated=True)
        c = cfg.copy()
        c.prefix = got
        return Repair("config", "set_prefix", sig.id,
                      f"--prefix {current!r} -> {got!r} ({inferred.get('method')})", config=c,
                      from_step=sig.action.get("from_step", "scaffold"))

    def _determinism_ladder(self, sig, text, cfg, ctx):
        env, flag_lists = self._effective(cfg, ctx.get("spec"))
        noise, tol = ctx.get("noise"), ctx.get("tol") or 0.02
        fw = framework_of(cfg, ctx.get("spec"))
        for rung in sig.action.get("rungs") or []:
            if rung.get("when") == "moe" and not ctx.get("is_moe"):
                continue
            if rung.get("frameworks") and fw not in rung["frameworks"]:
                continue        # e.g. VLLM_ROCM_USE_AITER_* / --no-enable-prefix-caching mean nothing to SGLang
            if "env" in rung and all(str(env.get(k)) == str(v) for k, v in rung["env"].items()):
                continue
            if "serve_flag" in rung and any(F.get(fl, F.parse_flag_spec(rung["serve_flag"])[0]) is not None
                                            for fl in flag_lists):
                continue
            c = cfg.copy()
            for k, v in (rung.get("env") or {}).items():
                c.set_env(k, v)
            if "serve_flag" in rung:
                c.set_serve_flag(*F.parse_flag_spec(rung["serve_flag"]))
            what = ", ".join([f"{k}={v}" for k, v in (rung.get("env") or {}).items()] +
                             ([rung["serve_flag"]] if "serve_flag" in rung else []))
            note = ""
            if rung.get("id") == "sorted_moe_topk":
                note = (" (top-k order symptom: noise %g below tol %g)" % (noise, tol)) if noise is not None and \
                    noise < tol else " (last rung)"
            return Repair("config", "determinism_ladder", sig.id,
                          f"rung {rung.get('id')}: {what}; BASELINE_NOISE before: {noise}{note}", config=c,
                          from_step=sig.action.get("from_step", "scaffold"), rung=rung.get("id"))
        return self.escalate(sig, f"determinism ladder exhausted for framework {fw} (BASELINE_NOISE {noise})")

    def _reduce_memory(self, sig, text, cfg, ctx):
        a = sig.action
        spec = ctx.get("spec") or {}
        fw = framework_of(cfg, spec)
        knobs = (a.get("knobs") or {}).get(fw)
        if not knobs:
            return Repair("none", "give_up", sig.id, f"no memory knobs for framework {fw} in the signature table",
                          reason=f"reduce_memory: framework {fw} has no knobs")
        max_len, frac = knobs["max_len"], knobs["mem_fraction"]
        flags = self._effective(cfg, spec)[1][0]
        maxctx = cfg.max_context(spec)
        target = maxctx + int(a.get("margin", 8192)) if maxctx else None
        mml = F.get(flags, max_len)
        c = cfg.copy()
        if target and (mml is None or _int(mml) is None or _int(mml) > target):
            c.set_serve_flag(max_len, str(target))
            return Repair("config", "reduce_memory", sig.id, f"{max_len} {mml} -> {target} (max context "
                          f"{maxctx} + {a.get('margin', 8192)})", config=c, from_step=a.get("from_step", "capture"))
        gmu = _float(F.get(flags, frac)) or float(knobs.get("mem_fraction_default", 0.9))
        step = float(a.get("gpu_memory_utilization_step", 0.05))
        kv_small = any(s in text for s in ("stored in KV cache", "available KV cache memory", "KV cache is too small",
                                           "No available memory for the cache blocks"))
        new = round(gmu + step, 2) if kv_small else round(gmu - step, 2)
        if kv_small and new > 0.95 or not kv_small and new < float(a.get("gpu_memory_utilization_floor", 0.6)):
            return self.escalate(sig, f"{max_len} already {mml} and {frac} {gmu} at its bound")
        c.set_serve_flag(frac, f"{new:g}")
        return Repair("config", "reduce_memory", sig.id,
                      f"{frac} {gmu:g} -> {new:g} ({'KV cache too small' if kv_small else 'OOM'})",
                      config=c, from_step=a.get("from_step", "capture"))

    def _retry(self, sig, text, cfg, ctx):
        phase = ctx.get("failed_phase")
        if phase == "verify":
            return Repair("retry", "retry", sig.id, "rerun verify", config=cfg.copy(), phases=["verify"],
                          backoff_s=sig.action.get("backoff_s", 0))
        return Repair("retry", "retry", sig.id, f"rerun from {ctx.get('failed_step') or 'scaffold'}",
                      config=cfg.copy(), from_step=ctx.get("failed_step") or "scaffold", phases=["run", "verify"],
                      backoff_s=sig.action.get("backoff_s", 0))


def framework_of(cfg, spec=None):
    """The serving framework the freeze runs (lower case): ``spec.framework`` (``{"name"}`` or a name), else
    ``--framework``, else ``--framework-info``'s name, else ``vllm`` (the harness's default)."""
    fw = (spec or {}).get("framework")
    name = fw.get("name") if isinstance(fw, dict) else fw
    if not name:
        name = cfg.framework
    if not name and cfg.framework_info:
        try:
            name = (json.loads(cfg.framework_info) or {}).get("name")
        except (ValueError, AttributeError):
            name = None
    return str(name or "vllm").strip().lower()


def _int(x):
    try:
        return int(str(x))
    except (TypeError, ValueError):
        return None


def _float(x):
    try:
        return float(str(x))
    except (TypeError, ValueError):
        return None
