"""Compile a diffverify harness once, run the candidate-vs-oracle differential
across a shape/seed grid, and aggregate the G3 verdict."""

from __future__ import annotations

import os
import re
import shutil
import statistics
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Optional

from . import harness as harnessmod
from . import launchspec as lsmod

_RESULT = re.compile(
    r"RESULT n=(\d+) seed=(\d+) cos=(\S+) maxdiff=(\S+) guard=(\S+) intbad=(-?\d+) "
    r"cand_ms=(\S+) oracle_ms=(\S+) => (PASS|FAIL)")


@dataclass
class Run:
    n: int
    seed: int
    cos: float
    maxdiff: float
    guard_ok: bool
    intbad: int
    passed: bool
    cand_ms: float = -1.0
    oracle_ms: float = -1.0
    raw: str = ""

    @property
    def speedup(self) -> float:
        if self.cand_ms is None or self.cand_ms <= 0 or self.oracle_ms <= 0:
            return float("nan")
        return self.oracle_ms / self.cand_ms


@dataclass
class Result:
    kernel: str
    candidate: str
    oracle: str
    arch: str
    cos_threshold: float
    runs: list[Run] = field(default_factory=list)
    compile_error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return (self.compile_error is None and bool(self.runs)
                and all(r.passed for r in self.runs))

    @property
    def min_cos(self) -> float:
        return min((r.cos for r in self.runs), default=float("nan"))

    @property
    def worst_maxdiff(self) -> float:
        return max((r.maxdiff for r in self.runs), default=float("nan"))

    @property
    def guard_violation(self) -> bool:
        return any(not r.guard_ok for r in self.runs)

    @property
    def _speedups(self) -> list[float]:
        return [r.speedup for r in self.runs
                if r.speedup == r.speedup and r.speedup > 0]  # drop NaN

    @property
    def median_speedup(self) -> float:
        s = self._speedups
        return statistics.median(s) if s else float("nan")

    @property
    def speedup_cov(self) -> float:
        """Worst within-shape coefficient of variation of candidate ms (a jitter
        indicator). Grouped by N so differing workloads don't inflate it."""
        by_n: dict[int, list[float]] = {}
        for r in self.runs:
            if r.cand_ms and r.cand_ms > 0:
                by_n.setdefault(r.n, []).append(r.cand_ms)
        covs = []
        for times in by_n.values():
            if len(times) >= 2:
                m = statistics.mean(times)
                if m:
                    covs.append(statistics.pstdev(times) / m)
        return max(covs) if covs else 0.0

    def to_dict(self) -> dict:
        return {
            "kernel": self.kernel, "candidate": self.candidate,
            "oracle": self.oracle, "arch": self.arch,
            "cos_threshold": self.cos_threshold, "ok": self.ok,
            "min_cos": self.min_cos, "worst_maxdiff": self.worst_maxdiff,
            "guard_violation": self.guard_violation,
            "median_speedup": self.median_speedup, "speedup_cov": self.speedup_cov,
            "compile_error": self.compile_error,
            "runs": [{"n": r.n, "seed": r.seed, "cos": r.cos,
                      "maxdiff": r.maxdiff, "guard_ok": r.guard_ok,
                      "intbad": r.intbad, "passed": r.passed,
                      "cand_ms": r.cand_ms, "oracle_ms": r.oracle_ms,
                      "speedup": r.speedup} for r in self.runs],
        }


def _find_hipcc() -> str:
    for c in ("hipcc", "/opt/rocm/bin/hipcc"):
        p = shutil.which(c) or (c if os.path.isfile(c) else None)
        if p:
            return p
    raise FileNotFoundError("hipcc not found (need ROCm; run inside the container)")


def _compile(text: str, kernel: str, arch: str, workdir: str) -> str:
    hipcc = _find_hipcc()
    cpp = os.path.join(workdir, f"{kernel}_diff.cpp")
    binp = os.path.join(workdir, f"{kernel}_diff")
    with open(cpp, "w") as f:
        f.write(text)
    cc = subprocess.run([hipcc, f"--offload-arch={arch}", cpp, "-o", binp],
                        capture_output=True, text=True)
    if cc.returncode != 0:
        raise RuntimeError(cc.stderr.strip())
    return binp


def _run_once(binp: str, cand: str, oracle: str, n: int, seed: int,
              block: int, cos_threshold: float, iters: int) -> Run:
    cmd = [binp, cand, "--oracle", oracle, "--n", str(n), "--seed", str(seed),
           "--block", str(block), "--cos", str(cos_threshold)]
    if iters:
        cmd += ["--iters", str(iters)]
    cp = subprocess.run(cmd, capture_output=True, text=True)
    m = _RESULT.search(cp.stdout)
    if not m:
        return Run(n, seed, float("nan"), float("nan"), False, -1, False,
                   raw=cp.stdout + cp.stderr)
    return Run(n=n, seed=seed, cos=float(m.group(3)), maxdiff=float(m.group(4)),
               guard_ok=(m.group(5) == "ok"), intbad=int(m.group(6)),
               passed=(m.group(9) == "PASS"),
               cand_ms=float(m.group(7)), oracle_ms=float(m.group(8)),
               raw=cp.stdout)


def profile_command(binp: str, candidate: str, oracle: str, spec: "lsmod.LaunchSpec",
                    *, iters: int = 50) -> str:
    """The exact command line that dispatches the candidate kernel through the
    compiled diffverify harness, for the profiler to attach to (Linex splits it on
    whitespace). Pure/deterministic — unit-tested without a GPU."""
    return (f"{binp} {candidate} --oracle {oracle} --n {spec.n} "
            f"--seed {spec.seed} --block {spec.block} "
            f"--cos {spec.cos_threshold} --iters {int(iters)}")


def build_harness_binary(oracle: str, kernel: str, arch: str = "gfx942",
                         spec: Optional[lsmod.LaunchSpec] = None,
                         shapes: Optional[list[int]] = None, block: Optional[int] = None,
                         seed: int = 1234, cos_threshold: float = 0.9999,
                         pack: int = 1) -> tuple[str, str, "lsmod.LaunchSpec"]:
    """Compile the diffverify dispatch harness and RETURN the binary (without
    deleting the workdir), so a profiler can attach to the kernel's OWN synthetic
    dispatch — no external ``profile_bin`` needed. Caller owns cleanup of the
    returned workdir. Raises on a missing toolchain / compile error.

    Returns ``(binary_path, workdir, spec)``.
    """
    shapes = shapes or [4096]
    if spec is None:
        spec = lsmod.infer(oracle, kernel, n=shapes[0], block=block,
                           seed=seed, cos_threshold=cos_threshold, pack=pack)
    text = harnessmod.render(spec)
    workdir = tempfile.mkdtemp(prefix="asm_profbench_")
    binp = _compile(text, kernel, arch, workdir)
    return binp, workdir, spec


def verify(candidate: str, oracle: str, kernel: str, arch: str = "gfx942",
           shapes: Optional[list[int]] = None, seeds: Optional[list[int]] = None,
           block: Optional[int] = None, cos_threshold: float = 0.9999,
           iters: int = 0, spec: Optional[lsmod.LaunchSpec] = None,
           pack: int = 1, keep: bool = False) -> Result:
    shapes = shapes or [4096]
    seeds = seeds or [1234]
    if spec is None:
        spec = lsmod.infer(oracle, kernel, n=shapes[0], block=block,
                           seed=seeds[0], cos_threshold=cos_threshold, pack=pack)
    text = harnessmod.render(spec)
    res = Result(kernel=kernel, candidate=candidate, oracle=oracle, arch=arch,
                 cos_threshold=cos_threshold)
    workdir = tempfile.mkdtemp(prefix="diffverify_")
    try:
        try:
            binp = _compile(text, kernel, arch, workdir)
        except RuntimeError as e:
            res.compile_error = str(e)
            return res
        for n in shapes:
            for seed in seeds:
                res.runs.append(_run_once(binp, candidate, oracle, n, seed,
                                          spec.block, cos_threshold, iters))
    finally:
        if not keep:
            shutil.rmtree(workdir, ignore_errors=True)
    return res
