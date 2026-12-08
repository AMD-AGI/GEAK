"""``--fault-inject``: start from the three failures GUIDE B5 demonstrates, so the driver has to find and repair each.

1. the deployment regime: AITER MoE and AITER linear on (``VLLM_ROCM_USE_AITER=1``, ``..._MOE=1``, ``..._LINEAR=1``,
   no ``MK_SORTED_MOE_TOPK``), prefix caching on (``--enable-prefix-caching``) -> BASELINE_NOISE ladder;
2. the default module prefix ``model.layers.<index>`` passed explicitly (what init used before prefix inference;
   explicit, so a harness with inference still builds the layer under the wrong name) -> prefix repair;
3. a tiny synth_ref timeout (``--fault-timeout``, default 30 s) -> timeout raise.

The context grid is the caller's (pass a small one, e.g. ``--contexts 1024,20480``). ``apply`` returns the record
the report keeps under ``fault_inject``.
"""

from __future__ import annotations

import json
import os

DEPLOY_ENV = {"VLLM_ROCM_USE_AITER": "1", "VLLM_ROCM_USE_AITER_MOE": "1", "VLLM_ROCM_USE_AITER_LINEAR": "1"}
DETERMINISTIC_ONLY_ENV = ("MK_SORTED_MOE_TOPK",)


def representative_index(cfg):
    if cfg.index is not None:
        return cfg.index
    if cfg.source == "kf" and cfg.kf_pack:
        try:
            with open(os.path.join(cfg.kf_pack, "meta.json")) as fh:
                meta = json.load(fh)
        except (OSError, ValueError):
            return None
        if cfg.variant:
            return ((meta.get("layer_variants") or {}).get("representative_per_variant") or {}).get(cfg.variant)
        return meta.get("representative_index")
    return None


def apply(cfg, timeout_s=30):
    """Turn ``cfg`` into the fault-injected start (in place); the record of what changed."""
    before = cfg.snapshot()
    env = {k: v for k, v in cfg.env.items() if k not in DETERMINISTIC_ONLY_ENV}
    env.update(DEPLOY_ENV)
    cfg.env = env
    cfg.deterministic = False
    cfg.set_serve_flag("--enable-prefix-caching")
    idx = representative_index(cfg)
    cfg.prefix = f"model.layers.{idx}" if idx is not None else ""
    cfg.synth_ref_timeout = int(timeout_s)
    return {"faults": ["deployment regime (AITER MoE / linear on, prefix caching on)",
                       f"prefix {cfg.prefix or '(empty)'}", f"synth_ref timeout {int(timeout_s)} s"],
            "before": before, "after": cfg.snapshot()}
