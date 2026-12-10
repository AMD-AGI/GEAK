"""kerncap CLI — GEAK-minimal capture / replay / pair-harness tool."""

from __future__ import annotations

import logging
import os
import re

import click

from kerncap import __version__


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")


@click.group()
@click.version_option(version=__version__, prog_name="kerncap")
def main() -> None:
    """kerncap — GEAK-minimal HIP/Triton capture + generated-persistent harness."""


@main.command()
@click.argument("kernel_name")
@click.option("--cmd", required=True, help="Application command to run for capture.")
@click.option("--output", "-o", default=None, help="Output directory (contains capture/).")
@click.option("--language", type=click.Choice(["hip", "triton"]), default=None)
@click.option("--dispatch", default=-1, show_default=True, help="Dispatch index (-1 = first).")
@click.option("--timeout", default=300, show_default=True, help="Capture timeout seconds.")
@click.option(
    "--triton-backend",
    type=click.Choice(["hsa", "python"]),
    default="hsa",
    show_default=True,
)
@click.option("--source-dir", default=None, hidden=True)
@click.option("--define", "-D", multiple=True, hidden=True)
@click.option("--verbose", is_flag=True)
def extract(
    kernel_name: str,
    cmd: str,
    output: str | None,
    language: str | None,
    dispatch: int,
    timeout: int,
    triton_backend: str,
    source_dir: str | None,
    define: tuple[str, ...],
    verbose: bool,
) -> None:
    """Capture a kernel dispatch (no standalone reproducer generation)."""
    _setup_logging(verbose)
    from kerncap.extract import run_extract

    result = run_extract(
        kernel_name=kernel_name,
        cmd=cmd,
        source_dir=source_dir,
        output=output,
        language=language,
        dispatch=dispatch,
        defines=list(define) or None,
        timeout=timeout,
        triton_backend=triton_backend,
    )
    click.echo(f"capture ready: {result.capture_dir}")
    click.echo(f"  validate: kerncap validate {result.output_dir}")
    click.echo(f"  harness:  kerncap generate-pair-harness --help")


@main.command("generate-pair-harness")
@click.argument("capture_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--reference-hsaco", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--optimized-hsaco", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--output", "-o", required=True, type=click.Path(file_okay=False))
@click.option("--verbose", is_flag=True)
def generate_pair_harness(
    capture_dir: str,
    reference_hsaco: str,
    optimized_hsaco: str,
    output: str,
    verbose: bool,
) -> None:
    """Generate a capture-specific HSACO pair harness project."""
    _setup_logging(verbose)
    from kerncap.pair_harness import generate_pair_harness as generate

    path = generate(
        capture_dir=capture_dir,
        reference_hsaco=reference_hsaco,
        optimized_hsaco=optimized_hsaco,
        output_dir=output,
    )
    click.echo(f"pair harness written to {path}")


@main.command()
@click.argument("reproducer_dir")
@click.option("--hsaco", default=None, type=click.Path(exists=True, dir_okay=False))
@click.option("--iterations", default=None, type=int)
@click.option("--dump-output", is_flag=True)
@click.option("--hip-launch", is_flag=True)
@click.option("--paired-hsaco", default=None, type=click.Path(exists=True, dir_okay=False))
@click.option("--paired-blocks", default=5, show_default=True, type=int)
@click.option("--paired-warmup", default=20, show_default=True, type=int)
@click.option("--paired-start-index", default=0, show_default=True, type=int)
@click.option("--timeout", default=300.0, show_default=True, type=float)
@click.option("--verbose", is_flag=True)
def replay(
    reproducer_dir: str,
    hsaco: str | None,
    iterations: int | None,
    dump_output: bool,
    hip_launch: bool,
    paired_hsaco: str | None,
    paired_blocks: int,
    paired_warmup: int,
    paired_start_index: int,
    timeout: float,
    verbose: bool,
) -> None:
    """Replay a capture with kerncap-replay."""
    _setup_logging(verbose)
    from kerncap import Kerncap
    from kerncap.validator import format_replay_result

    result = Kerncap().replay(
        reproducer_dir=reproducer_dir,
        hsaco=hsaco,
        iterations=iterations,
        dump_output=dump_output,
        hip_launch=hip_launch,
        paired_hsaco=paired_hsaco,
        paired_blocks=paired_blocks,
        paired_warmup=paired_warmup,
        paired_start_index=paired_start_index,
        timeout=timeout,
    )
    if verbose and result.stdout:
        click.echo(result.stdout)
    if result.returncode != 0 and result.stderr:
        click.echo(result.stderr, err=True)
    effective_iters = iterations if iterations is not None else (300 if paired_hsaco else 1)
    click.echo(format_replay_result(
        result.returncode, effective_iters, result.timing_us, None, None))
    raise SystemExit(result.returncode)


@main.command()
@click.argument("reproducer_dir")
@click.option("--tolerance", default=1e-6, show_default=True, type=float)
@click.option("--rtol", default=1e-5, show_default=True, type=float)
@click.option("--hsaco", default=None, type=click.Path(exists=True, dir_okay=False))
@click.option("--hip-launch", is_flag=True)
@click.option("--verbose", is_flag=True)
def validate(
    reproducer_dir: str,
    tolerance: float,
    rtol: float,
    hsaco: str | None,
    hip_launch: bool,
    verbose: bool,
) -> None:
    """Validate a capture/reproducer against the captured reference."""
    _setup_logging(verbose)
    from kerncap.validator import format_result, validate_reproducer

    click.echo(f"Validating {reproducer_dir} ...")
    result = validate_reproducer(
        reproducer_dir=reproducer_dir,
        tolerance=tolerance,
        rtol=rtol,
        hsaco=hsaco,
        hip_launch=hip_launch,
    )
    if verbose and result.details:
        for line in result.details:
            click.echo(line)
    click.echo(format_result(result))
    raise SystemExit(0 if result.passed else 1)


# Silence unused-import linters for re (kept for parity with upstream CLI helpers).
_ = re
_ = os
