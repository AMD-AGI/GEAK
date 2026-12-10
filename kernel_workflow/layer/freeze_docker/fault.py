"""``--fault-inject``: start from the three failures GUIDE B5 demonstrates, so the driver has to find and repair each.

1. the deployment regime: AITER MoE and AITER linear on (``VLLM_ROCM_USE_AITER=1``, ``..._MOE=1``, ``..._LINEAR=1``,
   no ``MK_SORTED_MOE_TOPK``), prefix caching on (``--enable-prefix-caching``) -> BASELINE_NOISE ladder;
2. the prefix (``--fault-prefix``): ``empty`` (default, GUIDE B5: no ``--prefix``; a harness without A2 falls back to
   ``model.layers.<index>``, a harness with A2 infers it or stops with LAYER_PREFIX_UNRESOLVED) or ``default``
   (``model.layers.<index>`` passed explicitly, so a harness with A2 inference still builds the layer under the wrong
   name) -> prefix repair;
3. a tiny synth_ref timeout (``--fault-timeout``, default 30 s) -> timeout raise.

The context grid is the caller's (pass a small one, e.g. ``--contexts 1024,20480``). ``apply`` returns the record
the report keeps under ``fault_inject``.
"""

from __future__ import annotations

DEPLOY_ENV = {"VLLM_ROCM_USE_AITER": "1", "VLLM_ROCM_USE_AITER_MOE": "1", "VLLM_ROCM_USE_AITER_LINEAR": "1"}
DETERMINISTIC_ONLY_ENV = ("MK_SORTED_MOE_TOPK",)
PREFIX_MODES = ("empty", "default")


def representative_index(cfg):
    return cfg.layer_index()


def apply(cfg, timeout_s=30, prefix_mode="empty"):
    """Turn ``cfg`` into the fault-injected start (in place); the record of what changed."""
    if prefix_mode not in PREFIX_MODES:
        raise ValueError(f"fault prefix {prefix_mode!r} not in {PREFIX_MODES}")
    before = cfg.snapshot()
    env = {k: v for k, v in cfg.env.items() if k not in DETERMINISTIC_ONLY_ENV}
    env.update(DEPLOY_ENV)
    cfg.env = env
    cfg.deterministic = False
    cfg.set_serve_flag("--enable-prefix-caching")
    if prefix_mode == "empty":
        cfg.prefix = ""
    else:
        idx = representative_index(cfg)
        cfg.prefix = f"model.layers.{idx}" if idx is not None else ""
    cfg.synth_ref_timeout = int(timeout_s)
    return {"faults": ["deployment regime (AITER MoE / linear on, prefix caching on)",
                       f"prefix {cfg.prefix or '(empty)'}", f"synth_ref timeout {int(timeout_s)} s"],
            "prefix_mode": prefix_mode, "before": before, "after": cfg.snapshot()}
