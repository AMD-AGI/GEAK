"""One attempt's freeze configuration and the harness commands it turns into.

``FreezeConfig`` holds what a config-level repair may change (environment, serve flags, prefix, synth_ref timeout,
widths / contexts, the deterministic switch) next to the fixed inputs (model, GPU group, task, the init / KF
arguments). The spec is always (re)written by ``freeze_layer.py init`` or ``freeze_plan.py from-kf`` from these
parameters: freeze_docker never edits ``freeze_spec.json``.

``HarnessCaps`` reads which options the harness in use (source repo or overlay) has, so the commands work before
and after the interface changes of GUIDE A1-A4 land (``--synth-ref-timeout``, ``--deterministic``, from-kf
``--env`` / ``--drop-flag`` / ``--serve-flag`` / ``--widths`` / ``--contexts``, prefix inference).
"""

from __future__ import annotations

import copy
import json
import os
import re

from . import flags as F

STEPS = ("scaffold", "capture", "generate", "pin", "smoke", "controls", "static")
MOE_CONFIG_KEYS = ("n_routed_experts", "num_experts", "num_local_experts", "moe_intermediate_size", "num_experts_per_tok")
# A2 may name its inference function any of these (first found is called); see prefix.harness_prefix
PREFIX_FNS = ("infer_layer_prefix", "infer_prefix", "infer_served_prefix", "served_layer_prefix", "resolve_layer_prefix")


def step_index(step):
    return STEPS.index(step) if step in STEPS else len(STEPS)


def earlier_step(a, b):
    """The earlier of two freeze steps (None = no step)."""
    if a is None:
        return b
    if b is None:
        return a
    return a if step_index(a) <= step_index(b) else b


class HarnessCaps:
    """Options the harness scripts under ``scripts_dir`` accept (read from their source text, no import)."""

    def __init__(self, scripts_dir):
        self.scripts_dir = scripts_dir
        fl = _read(os.path.join(scripts_dir, "freeze_layer.py"))
        fp = _read(os.path.join(scripts_dir, "freeze_plan.py"))
        kf = _from_kf_source(fp)
        self.init_synth_ref_timeout = '"--synth-ref-timeout"' in fl
        self.init_deterministic = '"--deterministic"' in fl
        self.init_deploy_regime = '"--deploy-regime"' in fl
        self.kf_synth_ref_timeout = '"--synth-ref-timeout"' in kf
        self.kf_deterministic = '"--deterministic"' in kf
        self.kf_env = '"--env"' in kf
        self.kf_drop_flag = '"--drop-flag"' in kf
        self.kf_serve_flag = '"--serve-flag"' in kf
        self.kf_grid = '"--widths"' in kf and '"--contexts"' in kf
        self.prefix_fn = next((n for n in PREFIX_FNS if re.search(rf"^def {n}\(", fl, re.M)), None)
        self.preflight = "FREEZE_PREFLIGHT" in fl

    def as_dict(self):
        return {k: v for k, v in vars(self).items() if k != "scripts_dir"}


def _int_or_none(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _read(path):
    try:
        with open(path) as fh:
            return fh.read()
    except OSError:
        return ""


def _from_kf_source(text):
    """The source of ``freeze_plan.from_kf`` (its own argparser), '' when absent."""
    m = re.search(r"^def from_kf\(.*?(?=^def |\Z)", text, re.M | re.S)
    return m.group(0) if m else ""


class Unsupported(RuntimeError):
    """The harness in use cannot express this configuration (an interface change it does not have yet)."""


class FreezeConfig:
    """See the module docstring. ``source`` is ``init`` (direct arguments) or ``kf`` (a KF L4 info pack)."""

    FIELDS = ("source", "model", "gpus", "tp", "task", "kind", "target", "index", "layer_indices", "contexts", "widths",
              "framework", "tol", "steps", "init_args", "kf_pack", "variant", "kf_args", "serve_flags", "env",
              "drop_flags", "set_flags", "prefix", "synth_ref_timeout", "deterministic", "plan", "expected_gfx",
              "image_digest", "framework_src", "framework_info", "gfx", "deploy_regime")

    def __init__(self, **kw):
        self.source = "init"
        self.model = ""
        self.gpus = ""
        self.tp = None
        self.task = ""
        self.kind = ""
        self.target = ""
        self.index = None
        self.layer_indices = ""
        self.contexts = ""
        self.widths = ""
        self.framework = ""
        self.tol = None
        self.steps = None
        self.init_args = []        # extra freeze_layer init arguments, verbatim
        self.kf_pack = ""
        self.variant = ""
        self.kf_args = []          # extra from-kf arguments, verbatim
        self.serve_flags = []      # init: the deployed serve flags (base, before drop / set)
        self.env = {}              # init: the whole env; kf: overrides of the pack's env
        self.drop_flags = []
        self.set_flags = []        # [[name, value-or-None]]
        self.prefix = ""
        self.synth_ref_timeout = None
        self.deterministic = False
        self.plan = True
        self.expected_gfx = ""
        self.image_digest = ""
        self.framework_src = ""
        self.framework_info = ""   # json text (from plan_draft.json)
        self.gfx = ""
        # init: the deployment regime {"serve_flags", "env"} the run started from (pin_deploy_regime); repairs change
        # serve_flags / env / the flag ops, never this. kf: unused (from-kf records the pack's own deploy regime)
        self.deploy_regime = None
        for k, v in kw.items():
            if k not in self.FIELDS:
                raise TypeError(f"FreezeConfig: unknown field {k}")
            setattr(self, k, v)
        if self.source not in ("init", "kf"):
            raise ValueError(f"source {self.source!r}")

    # -- derived ------------------------------------------------------------------------------------

    @property
    def group(self):
        return [int(x) for x in str(self.gpus).split("+") if x.strip()]

    @property
    def leader(self):
        return str(self.group[0])

    @property
    def tp_size(self):
        return int(self.tp) if self.tp else len(self.group)

    @property
    def eval_dir(self):
        return os.path.dirname(os.path.dirname(os.path.abspath(self.task)))

    def layer_index(self, spec=None):
        """The representative layer index: the spec this attempt wrote (``spec["index"]``), else ``--index``, else
        the KF pack's ``meta.json`` (``representative_per_variant[variant]`` / ``representative_index``); None when
        none says."""
        if (spec or {}).get("index") is not None:
            return _int_or_none(spec["index"])
        if self.index is not None:
            return _int_or_none(self.index)
        if self.source == "kf" and self.kf_pack:
            try:
                with open(os.path.join(self.kf_pack, "meta.json")) as fh:
                    meta = json.load(fh)
            except (OSError, ValueError):
                return None
            if self.variant:
                return _int_or_none(((meta.get("layer_variants") or {}).get("representative_per_variant") or {})
                                    .get(self.variant))
            return _int_or_none(meta.get("representative_index"))
        return None

    def default_prefix(self, spec=None):
        """The prefix a harness without inference falls back to (``model.layers.<index>``)."""
        idx = self.layer_index(spec)
        return f"model.layers.{idx}" if idx is not None else ""

    def pin_deploy_regime(self):
        """init: record the starting regime (flags after the user's drop / set ops, the env) as the deployment
        regime, once; the repairs then only change the freeze regime handed to init."""
        if self.source == "init" and self.deploy_regime is None:
            self.deploy_regime = {"serve_flags": list(self.effective_serve_flags()),
                                  "env": {str(k): str(v) for k, v in self.env.items()}}
        return self.deploy_regime

    def regime_differs(self):
        """init: the flags / env handed to init are no longer the deployment regime (a repair changed them)."""
        d = self.deploy_regime
        if self.source != "init" or not d:
            return False
        return (list(d.get("serve_flags") or []) != list(self.effective_serve_flags())
                or dict(d.get("env") or {}) != {str(k): str(v) for k, v in self.env.items()})

    def effective_serve_flags(self):
        """init: the flags handed to init after the drop / set ops; kf: the ops alone (the pack holds the base)."""
        return F.apply_ops(self.serve_flags, self.drop_flags, [tuple(x) for x in self.set_flags])

    def copy(self):
        return FreezeConfig(**{k: copy.deepcopy(getattr(self, k)) for k in self.FIELDS})

    def to_dict(self):
        return {k: copy.deepcopy(getattr(self, k)) for k in self.FIELDS}

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.FIELDS})

    def snapshot(self, spec=None):
        """What the report records for an attempt: the knobs a repair changes, plus the effective spec values
        (``spec`` = the freeze_spec.json this attempt's init / from-kf wrote, when there is one)."""
        out = {"source": self.source, "env": dict(self.env), "drop_flags": list(self.drop_flags),
               "set_flags": [list(x) for x in self.set_flags], "prefix": self.prefix,
               "synth_ref_timeout": self.synth_ref_timeout, "deterministic": bool(self.deterministic),
               "contexts": self.contexts, "widths": self.widths}
        if self.source == "init":
            out["serve_flags"] = self.effective_serve_flags()
            out["deploy_regime"] = copy.deepcopy(self.deploy_regime)
        if spec:
            out["spec"] = {"env": spec.get("env"), "serve_flags": spec.get("serve_flags"),
                           "prefix": spec.get("prefix"), "contexts": spec.get("contexts"),
                           "widths": spec.get("widths"), "synth_ref_timeout": spec.get("synth_ref_timeout"),
                           "deploy_regime": spec.get("deploy_regime") or (spec.get("kf") or {}).get("deploy_regime")}
        return out

    # -- setters used by the repairs -----------------------------------------------------------------

    def set_env(self, key, value):
        self.env = dict(self.env, **{key: str(value)})

    def set_serve_flag(self, name, value=None):
        """Record a serve-flag set (replacing an earlier set of the same switch and any drop of it)."""
        keep = [x for x in self.set_flags if not F._same_switch(x[0], name)]
        self.set_flags = keep + [[name, value]]
        self.drop_flags = [d for d in self.drop_flags if not F._same_switch(d, name)]
        if value is None:                   # a switch: its opposite form goes (from-kf applies drops first)
            self.drop_flags.append("--" + name[5:] if name.startswith("--no-") else "--no-" + name[2:])

    def drop_serve_flag(self, name):
        self.set_flags = [x for x in self.set_flags if x[0] != name]
        if name not in self.drop_flags:
            self.drop_flags.append(name)

    # -- commands -------------------------------------------------------------------------------------

    def plan_argv(self, scripts, gpu_lock):
        """``freeze_plan.py`` (direct-arguments path: identity, run dir, draft kinds)."""
        if self.source != "init":
            raise Unsupported("freeze_plan runs on the direct-arguments path only (from-kf replaces it)")
        argv = ["python3", os.path.join(scripts, "freeze_plan.py"), "--model", self.model,
                "--exp-root", os.path.dirname(self.eval_dir), "--eval-dir", self.eval_dir,
                "--tp", str(self.tp_size), "--gpu-lock", gpu_lock, "--gpu-pool", self.leader]
        for flag, val in (("--framework", self.framework), ("--framework-src", self.framework_src),
                          ("--image-digest", self.image_digest), ("--expected-gfx", self.expected_gfx)):
            if val:
                argv += [flag, str(val)]
        for k, v in self.env.items():
            argv += ["--env", f"{k}={v}"]
        return argv + ["--"] + self.effective_serve_flags()

    def spec_argv(self, scripts, gpu_lock, caps):
        return self.init_argv(scripts, gpu_lock, caps) if self.source == "init" else \
            self.kf_argv(scripts, gpu_lock, caps)

    def init_argv(self, scripts, gpu_lock, caps):
        for name in ("kind", "target", "index", "layer_indices", "contexts"):
            if getattr(self, name) in (None, ""):
                raise Unsupported(f"init needs --{name.replace('_', '-')}")
        argv = ["python3", os.path.join(scripts, "freeze_layer.py"), "init", "--task", os.path.abspath(self.task),
                "--ut-mode", "lite", "--kind", self.kind, "--target", self.target, "--index", str(self.index),
                "--layer-indices", str(self.layer_indices), "--model", self.model, "--tp", str(self.tp_size),
                "--tp-groups", self.gpus, "--gpu-pool", self.leader, "--gpu-lock", gpu_lock,
                "--contexts", str(self.contexts), "--widths", str(self.widths or "1")]
        for flag, val in (("--prefix", self.prefix), ("--framework", self.framework),
                          ("--framework-info", self.framework_info), ("--gfx", self.gfx),
                          ("--tol", self.tol), ("--steps", self.steps)):
            if val not in (None, ""):
                argv += [flag, str(val)]
        if self.synth_ref_timeout and caps.init_synth_ref_timeout:
            argv += ["--synth-ref-timeout", str(int(self.synth_ref_timeout))]
        if self.deterministic:
            if not caps.init_deterministic:
                raise Unsupported("freeze_layer init has no --deterministic (GUIDE A3 not in this harness)")
            argv.append("--deterministic")
        for k, v in self.env.items():
            argv += ["--env", f"{k}={v}"]
        argv += list(self.init_args)
        flags = self.effective_serve_flags()
        if not flags:
            raise Unsupported("init needs the deployed serve flags (after --)")
        if self.regime_differs():
            # a repair changed the flags / env given to init: without --deploy-regime init would record the freeze
            # regime as the deployment one (freeze_spec.deploy_regime), and land / A/B would run the wrong regime
            if not caps.init_deploy_regime:
                raise Unsupported("freeze_layer init has no --deploy-regime (GUIDE A3 not in this harness): a repaired "
                                  "freeze regime would replace the deployment regime in the spec")
            argv += ["--deploy-regime", json.dumps(self.deploy_regime, sort_keys=True)]
        return argv + ["--"] + flags

    def kf_argv(self, scripts, gpu_lock, caps):
        argv = ["python3", os.path.join(scripts, "freeze_plan.py"), "from-kf", os.path.abspath(self.kf_pack),
                "--out", os.path.join(os.path.abspath(self.task), "freeze_spec.json"),
                "--tp-groups", self.gpus, "--gpu-pool", self.leader, "--gpu-lock", gpu_lock]
        for flag, val in (("--model", self.model), ("--variant", self.variant), ("--kind", self.kind),
                          ("--index", self.index), ("--prefix", self.prefix), ("--tol", self.tol),
                          ("--steps", self.steps)):
            if val not in (None, ""):
                argv += [flag, str(val)]
        if self.synth_ref_timeout and caps.kf_synth_ref_timeout:
            argv += ["--synth-ref-timeout", str(int(self.synth_ref_timeout))]
        missing = []
        if self.env:
            if not caps.kf_env:
                missing.append("--env")
            for k, v in self.env.items():
                argv += ["--env", f"{k}={v}"]
        if self.drop_flags:
            if not caps.kf_drop_flag:
                missing.append("--drop-flag")
            for d in self.drop_flags:
                argv += ["--drop-flag", d]
        if self.set_flags:
            if not caps.kf_serve_flag:
                missing.append("--serve-flag")
            for n, v in self.set_flags:
                argv += ["--serve-flag", n if v is None else f"{n}={v}"]
        if self.widths or self.contexts:
            if not caps.kf_grid:
                missing.append("--widths/--contexts")
            if self.widths:
                argv += ["--widths", str(self.widths)]
            if self.contexts:
                argv += ["--contexts", str(self.contexts)]
        if self.deterministic:
            if not caps.kf_deterministic:
                missing.append("--deterministic")
            argv.append("--deterministic")
        if missing:
            raise Unsupported(f"freeze_plan.py from-kf has no {', '.join(missing)} (GUIDE A3 not in this harness)")
        return argv + list(self.kf_args)

    def run_argv(self, scripts, from_step=None):
        argv = ["python3", os.path.join(scripts, "freeze_layer.py"), "run", "--task", os.path.abspath(self.task)]
        return argv + (["--from", from_step] if from_step else [])

    def verify_argv(self, scripts, gpu_lock):
        return ["bash", gpu_lock, self.leader, "python3", os.path.join(scripts, "verify_freeze.py"),
                "--task", os.path.abspath(self.task)]

    def infer_prefix_argv(self, layer_dir, out_json, index):
        """``index``: ``layer_index(spec)`` (a KF run may have no ``--index``)."""
        if index is None:
            raise Unsupported("prefix inference needs the layer index (none in the spec, --index or the KF pack)")
        return ["python3", "-m", "freeze_docker", "infer-prefix", "--model", self.model, "--index", str(int(index)),
                "--scripts", os.path.join(layer_dir, "scripts"), "--out", out_json]

    # -- facts --------------------------------------------------------------------------------------

    def is_moe(self):
        """MoE layer kind: the kind / target names it, or the model config has expert counts."""
        if re.search(r"moe", f"{self.kind} {self.target}", re.I):
            return True
        try:
            with open(os.path.join(self.model, "config.json")) as fh:
                cfg = json.load(fh)
        except (OSError, ValueError):
            return False
        subs = [cfg] + [v for v in cfg.values() if isinstance(v, dict)]
        return any(c.get(k) for c in subs for k in MOE_CONFIG_KEYS)

    def max_context(self, spec=None):
        vals = (spec or {}).get("contexts") or [int(x) for x in str(self.contexts or "").split(",") if x.strip()]
        return max(int(x) for x in vals) if vals else None
