"""Reproducer correctness validator.

For VA-faithful captures (HIP kernels), validates using kerncap-replay:
  - Baseline (no --hsaco): smoke test only — confirms replay runs without
    crashing but does not check numerical correctness.
  - Variant (--hsaco provided): runs replay twice (captured HSACO vs
    variant HSACO), compares post-execution memory byte-for-byte, and
    fails on any difference.

For Triton reproducers, runs the Python reproducer and compares outputs
against captured reference data using numpy allclose.
"""

import contextlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np


@dataclass
class ValidationResult:
    """Result of validating a reproducer.

    ``mode`` selects which Result-line schema applies and tells the CLI
    how to summarise the run.  ``details`` carries always-shown lines
    (build/run status, summary counts, failure rows); ``region_lines``
    carries the per-region/per-arg PASS noise that should only print
    on FAIL or under ``-v``.
    """

    passed: bool
    details: List[str]
    max_error: float = 0.0
    mode: str = "smoke"  # smoke, byte-exact, policy-aware, or numeric
    region_lines: List[str] = field(default_factory=list)
    # Structured fields populated by the byte-exact / numeric paths.
    # Leave None when not applicable; ``format_result`` falls back gracefully.
    regions_total: Optional[int] = None
    regions_identical: Optional[int] = None
    outputs_total: Optional[int] = None
    outputs_passed: Optional[int] = None
    atol: Optional[float] = None


def format_result(result: ValidationResult) -> str:
    """Render the canonical ``Result: ...`` line for a validation outcome.

    Same shape across smoke / byte-exact / numeric so a HIP user and a
    Triton user read the same footer.  Tail-grep-friendly: every line
    starts with ``Result: PASS`` or ``Result: FAIL``.
    """
    verdict = "PASS" if result.passed else "FAIL"

    if result.mode == "byte-exact":
        n_total = result.regions_total or 0
        n_id = result.regions_identical or 0
        if result.passed:
            return f"Result: {verdict}  (byte-exact, {n_id} of {n_total} regions identical)"
        n_diff = n_total - n_id
        return (
            f"Result: {verdict}  (byte-exact, "
            f"{n_id} of {n_total} regions identical, {n_diff} differ)"
        )

    if result.mode == "policy-aware":
        n_total = result.regions_total or 0
        n_equiv = result.regions_identical or 0
        if result.passed:
            return (
                f"Result: {verdict}  (policy-aware, "
                f"{n_equiv} of {n_total} regions equivalent)")
        return (
            f"Result: {verdict}  (policy-aware, "
            f"{n_equiv} of {n_total} regions equivalent, "
            f"{n_total - n_equiv} differ)")

    if result.mode == "numeric":
        atol_str = f"{result.atol:g}" if result.atol is not None else "1e-06"
        err_str = "nan" if math.isnan(result.max_error) else f"{result.max_error:.2e}"
        if result.passed:
            return f"Result: {verdict}  (numeric, max_error = {err_str}, atol = {atol_str})"
        n_total = result.outputs_total or 0
        n_passed = result.outputs_passed or 0
        n_diff = n_total - n_passed
        return (
            f"Result: {verdict}  (numeric, "
            f"{n_diff} of {n_total} outputs differ, "
            f"max_error = {err_str}, atol = {atol_str})"
        )

    # Default / smoke path -- no numeric or byte comparison was performed.
    return f"Result: {verdict}  (smoke)"


def format_replay_result(
    returncode: int,
    iterations: int,
    avg_us: Optional[float],
    min_us: Optional[float],
    max_us: Optional[float],
) -> str:
    """Render the canonical ``Result: ...`` line for a replay outcome.

    Mirrors :func:`format_result` so the user sees the same footer
    contract regardless of which subcommand they ran.
    """
    if returncode != 0:
        return f"Result: FAIL  (replay exited with code {returncode})"
    head = f"replayed {iterations} iteration(s) OK"
    timing = []
    if avg_us is not None:
        timing.append(f"avg = {avg_us:.2f} us")
    if min_us is not None:
        timing.append(f"min = {min_us:.2f}")
    if max_us is not None:
        timing.append(f"max = {max_us:.2f}")
    if timing:
        head = f"{head} ({', '.join(timing)})"
    return f"Result: PASS  {head}"


def validate_reproducer(
    reproducer_dir: str,
    tolerance: float = 1e-6,
    rtol: float = 1e-5,
    hsaco: Optional[str] = None,
    hip_launch: bool = False,
) -> ValidationResult:
    """Run a reproducer and compare outputs to captured reference.

    Parameters
    ----------
    reproducer_dir : str
        Path to the reproducer project directory.
    tolerance : float
        Absolute tolerance for np.allclose.
    rtol : float
        Relative tolerance for np.allclose.
    hsaco : str, optional
        Path to an alternative HSACO to replay instead of the captured
        one.  Used to validate recompiled / optimized kernels.
    hip_launch : bool
        Use the reconstructed HIP Module ABI launch path for VA-faithful
        captures instead of raw HSA dispatch.

    Returns
    -------
    ValidationResult
    """
    capture_dir = os.path.join(reproducer_dir, "capture")
    # Mirror ``replay``'s fallback (cli.py): callers may hand us the capture
    # dir itself rather than the reproducer parent. Without this, a path like
    # ``.../realcap_capture/capture`` resolves to ``.../capture/capture`` and
    # validate reports 0/0 regions even though the variant is byte-exact.
    if not os.path.isdir(capture_dir):
        capture_dir = reproducer_dir

    # New VA-faithful format: dispatch.json + memory_regions.json
    if os.path.isfile(os.path.join(capture_dir, "dispatch.json")):
        return _validate_replay(
            reproducer_dir, tolerance, rtol, hsaco=hsaco,
            hip_launch=hip_launch)

    # Legacy format: metadata.json
    meta_path = os.path.join(capture_dir, "metadata.json")
    if os.path.isfile(meta_path):
        with open(meta_path, "r") as f:
            metadata = json.load(f)

        if os.path.exists(os.path.join(reproducer_dir, "harness.hip")):
            return _validate_hsaco(reproducer_dir, metadata, tolerance, rtol)
        elif os.path.exists(os.path.join(reproducer_dir, "reproducer.hip")):
            return _validate_hip(reproducer_dir, metadata, tolerance, rtol)
        elif os.path.exists(os.path.join(reproducer_dir, "reproducer.py")):
            return _validate_triton(reproducer_dir, metadata, tolerance, rtol)

    # Triton reproducer (no capture dir needed)
    if os.path.exists(os.path.join(reproducer_dir, "reproducer.py")):
        meta_path = os.path.join(capture_dir, "metadata.json")
        metadata = {}
        if os.path.isfile(meta_path):
            with open(meta_path) as f:
                metadata = json.load(f)
        return _validate_triton(reproducer_dir, metadata, tolerance, rtol)

    return ValidationResult(
        passed=False,
        details=["No dispatch.json, metadata.json, or reproducer.py found"],
    )


def _validate_replay(
    reproducer_dir: str,
    atol: float,
    rtol: float,
    hsaco: Optional[str] = None,
    hip_launch: bool = False,
) -> ValidationResult:
    """Validate using kerncap-replay.

    With ``--hsaco`` (or when ``candidate.hsaco`` exists in the
    reproducer dir from a prior ``python3 reproducer.py`` run): runs
    replay twice (captured HSACO, then variant HSACO), compares
    post-execution memory regions byte-for-byte, and fails on any
    difference.

    Without ``--hsaco`` and no ``candidate.hsaco``: smoke test only --
    confirms the captured kernel replays without crashing.
    """
    from kerncap import _get_replay_path

    details: List[str] = []
    capture_dir = os.path.join(reproducer_dir, "capture")
    if not os.path.isdir(capture_dir):
        capture_dir = reproducer_dir

    try:
        replay_bin = _get_replay_path()
    except FileNotFoundError as e:
        return ValidationResult(passed=False, details=[str(e)])

    # Auto-pick up the rebuilt HSACO from the user's most recent edit-
    # rebuild step:
    #   * Triton-HSA: ``reproducer.py`` writes ``candidate.hsaco``.
    #   * HIP:        ``make recompile`` writes ``optimized.hsaco``.
    # Either way the user's loop collapses to
    # ``$EDITOR <variant> && <rebuild> && kerncap validate <dir>``
    # without remembering a flag or cache path.
    if not hsaco:
        for candidate_name in ("candidate.hsaco", "optimized.hsaco"):
            candidate = os.path.join(reproducer_dir, candidate_name)
            if os.path.isfile(candidate):
                hsaco = candidate
                details.append(f"Auto-detected rebuilt HSACO from prior rebuild: {candidate}")
                break

    if hsaco:
        return _validate_replay_variant(
            replay_bin,
            capture_dir,
            hsaco,
            details,
            hip_launch=hip_launch,
        )
    return _validate_replay_baseline(
        replay_bin, capture_dir, details, hip_launch=hip_launch)


def _run_replay(
    replay_bin: str,
    capture_dir: str,
    details: List[str],
    hsaco: Optional[str] = None,
    dump_output: bool = False,
    label: str = "Replay",
    hip_launch: bool = False,
) -> Optional[subprocess.CompletedProcess]:
    """Run kerncap-replay and append a labeled status header + stdout to *details*.

    The header ``<label>: OK (...)`` is appended in place so two back-to-back
    replays (baseline + variant) read top-to-bottom in the order they ran,
    instead of both headers stacking at the top with no way to tell which is
    which.

    Returns the CompletedProcess on success, or ``None`` after
    appending failure info to *details*.
    """
    cmd = [replay_bin, capture_dir]
    if dump_output:
        cmd.append("--dump-output")
    if hsaco:
        cmd.extend(["--hsaco", hsaco])
    if hip_launch:
        cmd.append("--hip-launch")

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        details.append(f"{label} failed (exit {proc.returncode}):\n{proc.stderr}")
        return None

    timing_line = ""
    body_lines: List[str] = []
    for line in proc.stdout.splitlines():
        if "Average GPU time:" in line:
            timing_line = line.strip()
        body_lines.append(line.rstrip())

    if timing_line:
        details.append(f"{label}: OK ({timing_line})")
    else:
        details.append(f"{label}: OK")
    details.extend(body_lines)

    return proc


def _validate_replay_baseline(
    replay_bin: str,
    capture_dir: str,
    details: List[str],
    hip_launch: bool = False,
) -> ValidationResult:
    """Smoke test: confirm the captured kernel replays without crashing."""
    proc = _run_replay(
        replay_bin, capture_dir, details, hip_launch=hip_launch)
    if proc is None:
        return ValidationResult(passed=False, details=details, mode="smoke")

    details.append("Baseline replay OK (smoke test — no variant HSACO to compare against)")
    return ValidationResult(passed=True, details=details, mode="smoke")


@contextlib.contextmanager
def _isolated_capture_view(capture_dir: str):
    """Private writable output namespace over immutable capture assets.

    The two-replay comparison writes into ``<capture>/output`` and moves it
    aside between runs. Done in the shared capture directory, two concurrent
    validations on different GPUs interleave and silently compare one run's
    baseline against the other's variant.
    """
    source_root = os.path.realpath(capture_dir)
    # Sit next to the capture rather than in /tmp: the dumps are copies of the
    # captured device regions, which routinely run to gigabytes, and the default
    # temp dir is often a small tmpfs.
    try:
        parent = tempfile.mkdtemp(
            prefix=".kerncap-validate-", dir=os.path.dirname(source_root))
    except OSError:
        parent = tempfile.mkdtemp(prefix="kerncap-validate-")
    try:
        view = os.path.join(parent, "capture_view")
        os.mkdir(view)
        for name in os.listdir(source_root):
            if name == "output":
                continue
            source = os.path.join(source_root, name)
            os.symlink(source, os.path.join(view, name),
                       target_is_directory=os.path.isdir(source))
        yield view
    finally:
        shutil.rmtree(parent, ignore_errors=True)


def _validate_replay_variant(
    replay_bin: str,
    capture_dir: str,
    hsaco: str,
    details: List[str],
    hip_launch: bool = False,
) -> ValidationResult:
    """Two-replay comparison: captured HSACO vs variant HSACO."""
    with _isolated_capture_view(capture_dir) as view_dir:
        return _validate_replay_variant_in_view(
            replay_bin, view_dir, hsaco, details, hip_launch=hip_launch)


def _validate_replay_variant_in_view(
    replay_bin: str,
    capture_dir: str,
    hsaco: str,
    details: List[str],
    hip_launch: bool = False,
) -> ValidationResult:
    """Runs the baseline replay with --dump-output, stashes the output
    directory, runs the variant replay, then compares every output
    region byte-for-byte. ``capture_dir`` must be a private view.
    """
    # --- baseline replay ---
    baseline_proc = _run_replay(
        replay_bin,
        capture_dir,
        details,
        dump_output=True,
        label="Baseline replay (captured HSACO)",
        hip_launch=hip_launch,
    )
    if baseline_proc is None:
        return ValidationResult(passed=False, details=details, mode="byte-exact")

    output_dir = os.path.join(capture_dir, "output")
    if not os.path.isdir(output_dir):
        details.append("Baseline produced no output directory")
        return ValidationResult(passed=False, details=details, mode="byte-exact")

    with tempfile.TemporaryDirectory() as tmpdir:
        baseline_dir = os.path.join(tmpdir, "output_baseline")
        shutil.move(output_dir, baseline_dir)

        # --- variant replay ---
        details.append("")
        variant_proc = _run_replay(
            replay_bin,
            capture_dir,
            details,
            hsaco=hsaco,
            dump_output=True,
            label=f"Variant replay ({hsaco})",
            hip_launch=hip_launch,
        )
        if variant_proc is None:
            return ValidationResult(passed=False, details=details, mode="byte-exact")

        if not os.path.isdir(output_dir):
            details.append("Variant produced no output directory")
            return ValidationResult(passed=False, details=details, mode="byte-exact")

        policy = None
        policy_path = os.path.join(capture_dir, "validation_policy.json")
        if os.path.isfile(policy_path):
            try:
                with open(policy_path) as f:
                    policy = json.load(f)
            except (OSError, ValueError, TypeError) as exc:
                details.append(f"Invalid validation_policy.json: {exc}")
                return ValidationResult(
                    passed=False, details=details, mode="byte-exact")
        return _compare_replay_outputs(
            baseline_dir, output_dir, details, policy=policy)


def _numeric_view(data: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "bfloat16":
        if data.size % 2:
            raise ValueError("bfloat16 range length must be divisible by 2")
        words = data.view(np.uint16).astype(np.uint32) << 16
        return words.view(np.float32)
    allowed = {"float16": np.float16, "float32": np.float32, "float64": np.float64}
    if dtype not in allowed:
        raise ValueError(
            f"unsupported validation dtype {dtype!r}; "
            "expected bfloat16/float16/float32/float64")
    np_dtype = np.dtype(allowed[dtype])
    if data.size % np_dtype.itemsize:
        raise ValueError(
            f"{dtype} range length must be divisible by {np_dtype.itemsize}")
    return data.view(np_dtype)


def _compare_region_with_policy(
    base_data: np.ndarray,
    var_data: np.ndarray,
    region_file: str,
    spec: dict,
) -> tuple[bool, str]:
    """Compare explicitly declared numeric ranges and exact bytes elsewhere."""
    if not isinstance(spec, dict) or not isinstance(spec.get("ranges"), list):
        raise ValueError(f"{region_file}: policy requires a ranges array")
    exact_mask = np.ones(base_data.size, dtype=bool)
    messages = []
    passed = True
    for index, rule in enumerate(spec["ranges"]):
        if not isinstance(rule, dict):
            raise ValueError(f"{region_file}: range {index} must be an object")
        offset = int(rule.get("offset", -1))
        length = int(rule.get("length", -1))
        end = offset + length
        if offset < 0 or length <= 0 or end > base_data.size:
            raise ValueError(
                f"{region_file}: range {index} [{offset}, {end}) is out of bounds")
        if not np.all(exact_mask[offset:end]):
            raise ValueError(f"{region_file}: range {index} overlaps another range")
        exact_mask[offset:end] = False
        dtype = str(rule.get("dtype", ""))
        baseline = _numeric_view(base_data[offset:end], dtype)
        variant = _numeric_view(var_data[offset:end], dtype)
        comparison = rule.get("comparison", "allclose")
        if comparison == "allclose":
            rtol = float(rule.get("rtol", 0.0))
            atol = float(rule.get("atol", 0.0))
            ok = bool(np.allclose(
                baseline, variant, rtol=rtol, atol=atol, equal_nan=True))
            messages.append(
                f"range {index} {dtype} allclose={'PASS' if ok else 'FAIL'} "
                f"(rtol={rtol:g}, atol={atol:g})")
        elif comparison == "cosine":
            minimum = float(rule.get("minimum", 1.0))
            x = baseline.astype(np.float64)
            y = variant.astype(np.float64)
            if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
                ok = False
                cosine = float("nan")
            else:
                denominator = float(np.linalg.norm(x) * np.linalg.norm(y))
                cosine = (
                    float(np.dot(x, y) / denominator)
                    if denominator > 0 else float(np.array_equal(x, y)))
                ok = cosine >= minimum
            messages.append(
                f"range {index} {dtype} cosine={'PASS' if ok else 'FAIL'} "
                f"({cosine:.8g} >= {minimum:.8g})")
        else:
            raise ValueError(
                f"{region_file}: unsupported comparison {comparison!r}")
        passed = passed and ok

    if spec.get("exact_outside_ranges", True):
        outside_ok = bool(np.array_equal(
            base_data[exact_mask], var_data[exact_mask]))
        messages.append(
            f"outside ranges exact={'PASS' if outside_ok else 'FAIL'}")
        passed = passed and outside_ok
    return passed, "; ".join(messages)


def _compare_replay_outputs(
    baseline_dir: str,
    variant_dir: str,
    details: List[str],
    policy: Optional[dict] = None,
) -> ValidationResult:
    """Byte-exact comparison of two replay output directories.

    Per-region PASS lines are emitted into ``region_lines`` (printed only
    on FAIL or under ``-v``); failures and summary counts go into
    ``details`` (always shown).  This stops big kernels from drowning the
    user in 200 lines of ``region_<addr>.bin: PASS (identical)``.
    """
    baseline_files = sorted(
        f for f in os.listdir(baseline_dir) if f.startswith("region_") and f.endswith(".bin")
    )
    variant_files = sorted(
        f for f in os.listdir(variant_dir) if f.startswith("region_") and f.endswith(".bin")
    )

    if not baseline_files:
        # Zero regions is never evidence of equivalence: it means the replay
        # dumped nothing, so nothing was actually checked.
        details.append("No output region files to compare")
        return ValidationResult(
            passed=False,
            details=details,
            mode="byte-exact",
            regions_total=0,
            regions_identical=0,
        )

    matched = set(baseline_files) & set(variant_files)
    only_baseline = set(baseline_files) - set(variant_files)
    only_variant = set(variant_files) - set(baseline_files)

    region_lines: List[str] = []
    all_passed = True
    n_total = len(set(baseline_files) | set(variant_files))
    n_identical = 0

    for f in sorted(only_baseline):
        details.append(f"  {f}: MISSING in variant output")
        all_passed = False
    for f in sorted(only_variant):
        details.append(f"  {f}: MISSING in baseline output")
        all_passed = False

    policy_regions = {}
    if policy is not None:
        if not isinstance(policy, dict) or policy.get("schema_version") != 1:
            details.append("Invalid validation policy: schema_version must be 1")
            return ValidationResult(
                passed=False, details=details, mode="byte-exact",
                regions_total=n_total, regions_identical=0)
        policy_regions = policy.get("regions", {})
        if not isinstance(policy_regions, dict):
            details.append("Invalid validation policy: regions must be an object")
            return ValidationResult(
                passed=False, details=details, mode="byte-exact",
                regions_total=n_total, regions_identical=0)

    for region_file in sorted(matched):
        base_data = np.fromfile(
            os.path.join(baseline_dir, region_file),
            dtype=np.uint8,
        )
        var_data = np.fromfile(
            os.path.join(variant_dir, region_file),
            dtype=np.uint8,
        )

        if base_data.size != var_data.size:
            details.append(
                f"  {region_file}: SIZE MISMATCH "
                f"baseline={base_data.size:,} variant={var_data.size:,}"
            )
            all_passed = False
            continue

        if base_data.size == 0:
            region_lines.append(f"  {region_file}: PASS (empty)")
            n_identical += 1
            continue

        region_policy = policy_regions.get(region_file)
        if region_policy is not None:
            try:
                equivalent, policy_detail = _compare_region_with_policy(
                    base_data, var_data, region_file, region_policy)
            except (ValueError, TypeError) as exc:
                details.append(f"  {region_file}: INVALID POLICY — {exc}")
                all_passed = False
                continue
            if equivalent:
                region_lines.append(
                    f"  {region_file}: PASS (policy-equivalent; {policy_detail})")
                n_identical += 1
            else:
                details.append(
                    f"  {region_file}: FAIL — validation policy mismatch; "
                    f"{policy_detail}")
                all_passed = False
            continue

        diff_count = int(np.sum(base_data != var_data))
        if diff_count == 0:
            region_lines.append(f"  {region_file}: PASS (identical)")
            n_identical += 1
        else:
            pct = 100.0 * diff_count / base_data.size
            details.append(
                f"  {region_file}: FAIL — {diff_count:,} bytes differ "
                f"({pct:.1f}% of {base_data.size:,} bytes)"
            )
            all_passed = False

    # Always show the rollup so the user has one numeric summary line.
    if policy_regions:
        details.append(
            f"  validation_policy.json applied to "
            f"{len(policy_regions)} region(s)")
    relation = "equivalent" if policy_regions else "identical"
    details.append(
        f"  {n_identical} of {n_total} regions {relation}"
        + ("" if all_passed else f" ({n_total - n_identical} differ)")
    )

    return ValidationResult(
        passed=all_passed,
        details=details,
        mode="policy-aware" if policy_regions else "byte-exact",
        region_lines=region_lines,
        regions_total=n_total,
        regions_identical=n_identical,
    )


def _validate_hsaco(
    reproducer_dir: str,
    metadata: dict,
    atol: float,
    rtol: float,
) -> ValidationResult:
    """Build and run an HSACO-based reproducer."""
    details: List[str] = []

    # Build the harness (and optionally the .hsaco from kernel.hip)
    build_proc = subprocess.run(
        ["make", "-C", reproducer_dir, "all"],
        capture_output=True,
        text=True,
    )
    if build_proc.returncode != 0:
        return ValidationResult(
            passed=False,
            details=[f"Build failed:\n{build_proc.stderr}"],
            mode="numeric",
        )
    details.append("Build: OK")

    # Check that kernel.hsaco exists
    hsaco_path = os.path.join(reproducer_dir, "kernel.hsaco")
    if not os.path.exists(hsaco_path):
        return ValidationResult(
            passed=False,
            details=details + ["kernel.hsaco not found — cannot run harness"],
            mode="numeric",
        )

    # Run
    run_proc = subprocess.run(
        ["./harness", "kernel.hsaco"],
        cwd=reproducer_dir,
        capture_output=True,
        text=True,
    )
    if run_proc.returncode != 0:
        return ValidationResult(
            passed=False,
            details=details + [f"Run failed (exit {run_proc.returncode}):\n{run_proc.stderr}"],
            mode="numeric",
        )
    details.append(f"Run: OK\n{run_proc.stdout.strip()}")

    return _compare_outputs(reproducer_dir, metadata, atol, rtol, details)


def _validate_hip(
    reproducer_dir: str,
    metadata: dict,
    atol: float,
    rtol: float,
) -> ValidationResult:
    """Build and run a HIP reproducer."""
    details: List[str] = []

    # Build
    build_proc = subprocess.run(
        ["make", "-C", reproducer_dir, "all"],
        capture_output=True,
        text=True,
    )
    if build_proc.returncode != 0:
        return ValidationResult(
            passed=False,
            details=[f"Build failed:\n{build_proc.stderr}"],
            mode="numeric",
        )
    details.append("Build: OK")

    # Run
    run_proc = subprocess.run(
        ["./reproducer"],
        cwd=reproducer_dir,
        capture_output=True,
        text=True,
    )
    if run_proc.returncode != 0:
        return ValidationResult(
            passed=False,
            details=details + [f"Run failed (exit {run_proc.returncode}):\n{run_proc.stderr}"],
            mode="numeric",
        )
    details.append(f"Run: OK\n{run_proc.stdout.strip()}")

    return _compare_outputs(reproducer_dir, metadata, atol, rtol, details)


def _validate_triton(
    reproducer_dir: str,
    metadata: dict,
    atol: float,
    rtol: float,
) -> ValidationResult:
    """Run a Triton reproducer."""
    details: List[str] = []

    run_proc = subprocess.run(
        ["python3", "reproducer.py"],
        cwd=reproducer_dir,
        capture_output=True,
        text=True,
    )
    if run_proc.returncode != 0:
        return ValidationResult(
            passed=False,
            details=[f"Run failed (exit {run_proc.returncode}):\n{run_proc.stderr}"],
            mode="numeric",
        )
    details.append(f"Run: OK\n{run_proc.stdout.strip()}")

    return _compare_outputs(reproducer_dir, metadata, atol, rtol, details)


def _compare_outputs(
    reproducer_dir: str,
    metadata: dict,
    atol: float,
    rtol: float,
    details: List[str],
) -> ValidationResult:
    """Compare reproducer outputs to captured reference data."""
    args = metadata.get("args", [])
    output_args = [a for a in args if a.get("is_pointer") and not a.get("is_const")]

    if not output_args:
        details.append("No output arguments to validate")
        return ValidationResult(
            passed=True,
            details=details,
            mode="numeric",
            atol=atol,
            outputs_total=0,
            outputs_passed=0,
        )

    all_passed = True
    max_error = 0.0
    n_passed = 0
    n_total = len(output_args)

    for arg in output_args:
        idx = arg["index"]
        # Prefer post-kernel reference output (ref_output_file) when
        # available; fall back to the pre-kernel capture (file).
        ref_file = arg.get("ref_output_file", arg["file"])
        ref_path = os.path.join(reproducer_dir, "capture", ref_file)
        if not os.path.exists(ref_path):
            ref_path = os.path.join(reproducer_dir, "capture", arg["file"])
        out_path = os.path.join(reproducer_dir, "reference_output", f"output_{idx}.bin")

        if not os.path.exists(out_path):
            details.append(f"  arg_{idx}: MISSING output file")
            all_passed = False
            continue

        if not os.path.exists(ref_path):
            details.append(f"  arg_{idx}: MISSING reference file")
            all_passed = False
            continue

        # Infer dtype — Triton captures use "torch_dtype", HIP uses "type"
        torch_dtype_str = arg.get("torch_dtype")
        if torch_dtype_str:
            dtype = _infer_numpy_dtype_from_torch(torch_dtype_str)
        else:
            dtype = _infer_numpy_dtype(arg.get("type", "float*"))

        ref_data = np.fromfile(ref_path, dtype=dtype)
        out_data = np.fromfile(out_path, dtype=dtype)

        if ref_data.shape != out_data.shape:
            details.append(f"  arg_{idx}: SHAPE MISMATCH ref={ref_data.shape} out={out_data.shape}")
            all_passed = False
            continue

        if ref_data.size == 0:
            details.append(f"  arg_{idx}: EMPTY (0 elements)")
            continue

        diff = np.abs(ref_data.astype(np.float64) - out_data.astype(np.float64))
        nan_mask = np.isnan(diff)
        nan_count = int(np.sum(nan_mask))

        if nan_count > 0 and nan_count == diff.size:
            error = float("nan")
        elif nan_count > 0:
            error = float(np.nanmax(diff))
        else:
            error = float(np.max(diff))

        if nan_count > 0:
            max_error = float("nan")
        elif not math.isnan(max_error):
            max_error = max(max_error, error)

        close = np.allclose(ref_data, out_data, atol=atol, rtol=rtol, equal_nan=False)

        status = "PASS" if close and nan_count == 0 else "FAIL"
        if nan_count > 0:
            details.append(
                f"  arg_{idx}: {status} ({nan_count:,} NaN element(s) in diff out of {diff.size:,})"
            )
            details.append(
                "           Note: NaN values typically indicate uninitialized "
                "device memory, half-precision overflow, or buffer size "
                "misinterpretation (wrong dtype)."
            )
        else:
            details.append(f"  arg_{idx}: {status} (max_error={error:.2e}, atol={atol})")
        if status == "FAIL":
            all_passed = False
        else:
            n_passed += 1

    return ValidationResult(
        passed=all_passed,
        details=details,
        max_error=max_error,
        mode="numeric",
        atol=atol,
        outputs_total=n_total,
        outputs_passed=n_passed,
    )


def _infer_numpy_dtype(type_str: str) -> np.dtype:
    """Infer numpy dtype from a C/C++ type string."""
    t = type_str.replace("const ", "").replace("*", "").strip()
    mapping = {
        "float": np.float32,
        "double": np.float64,
        "int": np.int32,
        "unsigned int": np.uint32,
        "long": np.int64,
        "unsigned long": np.uint64,
        "short": np.int16,
        "unsigned short": np.uint16,
        "char": np.int8,
        "unsigned char": np.uint8,
        "__half": np.float16,
        "half": np.float16,
        "_Float16": np.float16,
        "__hip_bfloat16": np.float16,  # approximate
        "uint8_t": np.uint8,
        "int8_t": np.int8,
        "uint16_t": np.uint16,
        "int16_t": np.int16,
        "uint32_t": np.uint32,
        "int32_t": np.int32,
        "uint64_t": np.uint64,
        "int64_t": np.int64,
        "size_t": np.uint64,
    }
    return np.dtype(mapping.get(t, np.float32))


def _infer_numpy_dtype_from_torch(torch_dtype_str: str) -> np.dtype:
    """Infer numpy dtype from a torch dtype string (e.g. 'torch.float16')."""
    mapping = {
        "torch.float16": np.float16,
        "torch.float32": np.float32,
        "torch.float64": np.float64,
        "torch.bfloat16": np.uint16,  # raw bits; no native numpy bf16
        "torch.int8": np.int8,
        "torch.int16": np.int16,
        "torch.int32": np.int32,
        "torch.int64": np.int64,
        "torch.bool": np.bool_,
        "torch.uint8": np.uint8,
    }
    return np.dtype(mapping.get(torch_dtype_str, np.float32))
