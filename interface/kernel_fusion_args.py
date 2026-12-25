"""KernelFusion switch and knobs -> e2e workflow args ({} when off, the default).

On via handoff "kernel_fusion": true|{...}, env GEAK_KERNEL_FUSION=1|0, or CLI --kernel-fusion|--no-kernel-fusion
(CLI > env > handoff). An unusable knob is passed as kf_config_errors; it never stops the run.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

GEAK_ROOT = Path(__file__).resolve().parent.parent
FUSION_STRATEGY = GEAK_ROOT / "e2e_workflow" / "knowledge" / "kernel_fusion_skills" / "fusion-analysis" / "SKILL.md"

_KNOBS = {
    "strategy": ("GEAK_KF_STRATEGY", None),
    "prompt": ("GEAK_KF_PROMPT", "kf_prompt"),
    "trace_dir": ("GEAK_KF_TRACE_DIR", "kf_trace_dir"),
    "workload_summary": ("GEAK_KF_WORKLOAD_SUMMARY", "kf_workload_summary"),
    "topk_json": ("GEAK_KF_TOPK_JSON", "kf_topk_json"),
    "source_dirs": ("GEAK_KF_SOURCE_DIRS", "kf_source_dirs"),
    "implementable_levels": ("GEAK_KF_IMPLEMENTABLE_LEVELS", "kf_implementable_levels"),
    "unsupported_patterns": ("GEAK_KF_UNSUPPORTED_PATTERNS", "kf_unsupported_patterns"),
    "task": ("GEAK_KF_TASK", "kf_task"),
    "single_speedup_prior": ("GEAK_KF_SINGLE_SPEEDUP_PRIOR", "kf_single_speedup_prior"),
    "mega_skill": ("GEAK_KF_MEGA_SKILL", "kf_mega_skill"),
    # an L3 MegaKernel region's lane runs kernel_lane.js mode=mega on its region UT; kf_mega_args adds its args
    "mega_mode": ("GEAK_KF_MEGA_MODE", "kf_mega_mode"),
    "mega_args": ("GEAK_KF_MEGA_ARGS", "kf_mega_args"),
}
_PATH_ARGS = ("kf_prompt", "kf_trace_dir", "kf_workload_summary", "kf_topk_json")


def _truthy(v: Any) -> bool:
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def config(h: dict, flags: set[str] | frozenset = frozenset()) -> dict | None:
    raw = h.get("kernel_fusion")
    cfg: dict[str, Any] = dict(raw) if isinstance(raw, dict) else {}
    cfg["enabled"] = _truthy(cfg.get("enabled", True)) if isinstance(raw, dict) else (raw is not None and _truthy(raw))
    if os.environ.get("GEAK_KERNEL_FUSION", "").strip():
        cfg["enabled"] = _truthy(os.environ["GEAK_KERNEL_FUSION"])
    if "--kernel-fusion" in flags or "--no-kernel-fusion" in flags:
        cfg["enabled"] = "--no-kernel-fusion" not in flags
    for key, (env, _arg) in _KNOBS.items():
        if os.environ.get(env, "").strip():
            cfg[key] = os.environ[env].strip()
    return cfg if cfg["enabled"] else None


def prompt_files(cfg: dict) -> list[str]:
    strategy = cfg.get("strategy", True)
    files = [] if strategy in (False, "", "0", "false", "off") else [
        str(FUSION_STRATEGY if strategy in (True, None, "1", "true", "on") else strategy)]
    files += [p for p in str(cfg.get("prompt") or "").split(",") if p.strip()]
    return list(dict.fromkeys(str(Path(f.strip()).expanduser().resolve()) for f in files))


CAND_KEYS = ("id", "rank", "level", "region", "kernels", "phases", "occurrences", "m_range", "seam", "inputs_outputs",
             "launches_before", "launches_after", "region_pct_device_time", "est_gain_pct_expected", "difficulty",
             "bitwise_exact", "exclusive_with", "language", "fallback", "fused_design", "single_kernel_gain_pct_expected",
             "route", "gain_basis", "mega", "required_gpu_count", "comm", "est_gain_pct_lower", "est_gain_pct_upper", "shared_gain_pct", "fusion_only_gain_pct", "per_m_route",
             "composes_with", "step_deltas")
HOTSPOT_KEYS = ("kernel", "pct_gpu_time", "single_kernel_gain_pct_expected", "single_kernel_gain_pct_lower",
                "single_kernel_gain_pct_upper", "basis")


def slim_topk(d: dict) -> dict:
    cands = {str(c.get("id")): c for c in d.get("candidates") or [] if isinstance(c, dict)}
    out = {"candidates": [{k: c[k] for k in CAND_KEYS if k in c} for c in cands.values()],
           "recommended": [str(i) for i in d.get("recommended") or []]}
    hot = [{k: h[k] for k in HOTSPOT_KEYS if k in h} for h in d.get("hotspots") or [] if isinstance(h, dict) and h.get("kernel")]
    if hot:
        out["hotspots"] = hot
    return out


def _read_json(p: Path) -> dict | None:
    try:
        d = json.loads(p.read_text())
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def validate(args: dict) -> list[str]:
    probs = []
    for k in _PATH_ARGS:
        for p in str(args.get(k) or "").split(","):
            if p and not Path(p).exists():
                probs.append(f"{k} does not exist: {p}")
    if args.get("kf_topk_json") and Path(args["kf_topk_json"]).exists() and not (args.get("kf_topk") or {}).get("candidates"):
        probs.append(f"kf_topk_json has no candidates: {args['kf_topk_json']}")
    return probs


def build_args(cfg: dict) -> dict:
    a: dict[str, Any] = {"kernel_fusion": "true"}
    for key, (_env, arg) in _KNOBS.items():
        if arg and cfg.get(key) not in (None, ""):
            a[arg] = cfg[key]
    a["kf_prompt"] = ",".join(prompt_files(cfg))
    if isinstance(a.get("kf_mega_args"), str):
        # a JSON object of mode=mega args (env or CLI give it as text)
        a["kf_mega_args"] = json.loads(a["kf_mega_args"]) if a["kf_mega_args"].strip() else {}
    if "kf_mega_mode" in a:
        a["kf_mega_mode"] = "true" if _truthy(a["kf_mega_mode"]) else "false"
    ms = str(a.get("kf_mega_skill") or "")
    if ms and "://" not in ms:
        a["kf_mega_skill"] = str(Path(ms).expanduser().resolve())
    for path_key in _PATH_ARGS:
        if a.get(path_key):
            a[path_key] = ",".join(str(Path(p.strip()).expanduser().resolve())
                                   for p in str(a[path_key]).split(",") if p.strip())
    if a.get("kf_topk_json"):
        a["kf_topk"] = slim_topk(_read_json(Path(a["kf_topk_json"])) or {})
    return a


def workflow_args(h: dict, flags: set[str] | frozenset = frozenset()) -> dict:
    cfg = config(h, flags)
    if not cfg:
        return {}
    try:
        a = build_args(cfg)
    except Exception as e:
        return {"kernel_fusion": "true", "kf_config_errors": f"{type(e).__name__}: {e}"[:500]}
    probs = validate(a)
    if probs:
        a["kf_config_errors"] = "; ".join(probs)[:2000]
    return a
