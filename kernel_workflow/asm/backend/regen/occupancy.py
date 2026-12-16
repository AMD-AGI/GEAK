"""Occupancy analysis bridge to IntelliKit's ``vgpr_liveness.py``.

We don't reimplement liveness: we shell out to the third-party analyzer
(`tools/scripts/vgpr_liveness.py`), which classifies def/use per instruction,
builds live intervals + dead windows, and suggests high->low VGPR remaps to
cross occupancy tiers. We parse its ``--json`` and expose the remap mapping that
feeds ``patchloop.transforms.make_remap`` for the rebuild route.

⚠️ ARCH: the analyzer's *occupancy model* (512 unified VGPRs, alloc-by-4,
``max_waves = 512/alloc``, no wave cap) is **gfx950**. The liveness / dead-window
/ remap-suggestion logic is arch-independent, but the projected waves/SIMD need
gfx942 recalibration (CDNA3: per-SIMD VGPR file + a max-wave cap; AccVGPR split).
Treat the *suggestions* as actionable and the *occupancy numbers* as gfx950 until
recalibrated.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Optional

_REL = "../../../third_party/intellikit-asm-skills/tools/scripts/vgpr_liveness.py"


@dataclass
class Occupancy:
    declared_vgpr: Optional[int]
    observed_max_vgpr: Optional[int]
    current_waves: Optional[int]        # gfx950 model (recalibrate for gfx942)
    peak_live: Optional[int]
    remap: dict = field(default_factory=dict)   # high -> low (single refs only)
    raw: Optional[dict] = None
    error: Optional[str] = None


def _script_path() -> Optional[str]:
    env = os.environ.get("ASMOPT_VGPR_LIVENESS")
    if env and os.path.isfile(env):
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    cand = os.path.normpath(os.path.join(here, _REL))
    return cand if os.path.isfile(cand) else None


def analyze(s_path: str, target_vgprs: Optional[int] = None,
            python: Optional[str] = None) -> Occupancy:
    script = _script_path()
    if not script:
        return Occupancy(None, None, None, None, error="vgpr_liveness.py not found")
    cmd = [python or sys.executable, script, s_path, "--json"]
    if target_vgprs is not None:
        cmd += ["--target-vgprs", str(target_vgprs)]
    cp = subprocess.run(cmd, capture_output=True, text=True)
    if cp.returncode != 0:
        return Occupancy(None, None, None, None, error=cp.stderr.strip() or "analyzer failed")
    try:
        d = json.loads(cp.stdout)
    except json.JSONDecodeError as e:
        return Occupancy(None, None, None, None, error=f"bad json: {e}")
    rs = d.get("register_summary", {})
    # build a high->low mapping from the remap suggestions (vN strings)
    mapping: dict = {}
    for s in d.get("remapping_suggestions", []):
        hi = _vnum(s.get("high_vgpr"))
        lo = _vnum(s.get("low_vgpr"))
        if hi is not None and lo is not None:
            mapping[hi] = lo
    return Occupancy(
        declared_vgpr=rs.get("declared_vgpr_count"),
        observed_max_vgpr=rs.get("observed_max_vgpr"),
        current_waves=rs.get("current_waves_per_simd"),
        peak_live=rs.get("peak_simultaneously_live"),
        remap=mapping, raw=d)


def _vnum(v) -> Optional[int]:
    if isinstance(v, str) and v.startswith("v"):
        try:
            return int(v[1:])
        except ValueError:
            return None
    return None
