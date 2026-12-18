#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
"""Shared paths and process plumbing for running a hip-ep package from the GEAK
container.

The release package needs glibc 2.43 and the GEAK container has 2.35, so every
package binary is started through an Ubuntu 26.04 loader copied into a sysroot:

    <sysroot>/ld-linux-x86-64.so.2 --library-path <sysroot>:<pkg>/lib:<therock>/lib <exe> ...

The EP library is looked up relative to the CWD, so runs start in <pkg>/lib.
GPU runs hold the same serving-GPU lock as e2e_workflow/scripts/bench_e2e.sh,
so a model-level run never overlaps a GEAK serving benchmark.
"""
import contextlib
import dataclasses
import fcntl
import glob
import hashlib
import json
import os
import shutil
import shlex
import subprocess
import time

LOADER = "ld-linux-x86-64.so.2"
# The hip-ep release these tools drive. build_kernels.sh reads the same variable.
DEFAULT_TAG = "v0.5.3"
K = "lib/Runtime/Kernels"  # the kernel library's sources in the hip-ep tree

# The machine paths the tools read. None has a default: they differ per machine.
PATHS = {
    "HIPEP_PKG": "the hip-ep release package, unzipped",
    "HIPEP_THEROCK": "the TheRock dist the package pins",
    "HIPEP_SYSROOT": "a sysroot holding the Ubuntu 26.04 loader and runtime (glibc 2.43)",
    "HIPEP_PY": "a Python 3.14 with the package's OGA and ORT wheels",
    "HIPEP_SRC": "a hip-ep checkout at the release tag (build_kernels.sh clones it when missing)",
    "HIPEP_BUILD": "a hip-ep build dir (build_kernels.sh configures it when missing)",
}


def serving_lock_path():
    """The serving-GPU lock file: SERVING_GPU_LOCK, else bench_e2e.sh's default for this GPU set
    (it keys the name by $GPU, so a box serving on another card has its own lock)."""
    gpus = os.environ.get("GPU", "0").replace(",", "_")
    return os.environ.get("SERVING_GPU_LOCK", f"/tmp/geak_serving_gpu_{gpus}.lock")


def lock_wait():
    """Seconds a tool waits for the serving-GPU lock before it gives up."""
    return int(os.environ.get("SERVING_LOCK_WAIT", "7200"))


def require(name):
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"{name} is not set: {PATHS[name]}")
    return value


@dataclasses.dataclass
class Env:
    pkg: str
    therock: str
    sysroot: str

    @classmethod
    def from_environ(cls, pkg=None):
        return cls(
            pkg=os.path.abspath(pkg or require("HIPEP_PKG")),
            therock=require("HIPEP_THEROCK"),
            sysroot=require("HIPEP_SYSROOT"),
        )

    @property
    def lib(self):
        return os.path.join(self.pkg, "lib")

    @property
    def python(self):
        """The Python that runs OGA in-process (its wheel is cp314-only)."""
        return require("HIPEP_PY")


def pkg_argv(env, exe, args=()):
    """Command line that runs `exe` (absolute path) against `env.pkg`'s libraries."""
    libpath = ":".join((env.sysroot, env.lib, os.path.join(env.therock, "lib")))
    return [os.path.join(env.sysroot, LOADER), "--library-path", libpath, exe, *args]


def pkg_home(out_dir, pkg):
    """The HOME for runs of `pkg` under out_dir: one per package path, so two
    candidates that are both named `pkg` never share one."""
    pkg = os.path.abspath(pkg).rstrip("/")
    key = hashlib.sha1(pkg.encode()).hexdigest()[:8]
    return os.path.join(out_dir, f"home-{os.path.basename(pkg)}-{key}")


def clean_env(extra=None):
    """The host environment minus what would redirect a hip-ep run: a stale HIPDNN_* knob, or a
    library path that loads another package's kernels. Every GPU run here starts from this."""
    out = {k: v for k, v in os.environ.items()
           if not k.startswith(("HIPDNN_", "LD_LIBRARY_PATH", "LD_PRELOAD"))}
    out.update(extra or {})
    return out


def pkg_env(env, home, extra=None):
    """Process env for a package run. HOME and TMPDIR are the package's own: hip-ep
    keeps compiled models in the temp dir, keyed by the model alone, and kernel
    changes can leave them stale."""
    tmp = os.path.join(home, "tmp")
    os.makedirs(tmp, exist_ok=True)
    return clean_env({"HOME": home, "TMPDIR": tmp, "THEROCK_DIST": env.therock, **(extra or {})})


@contextlib.contextmanager
def hold_lock(path, wait_s):
    """Hold an exclusive flock on `path` for the duration of the block, waiting up to wait_s."""
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o666)
    try:
        deadline = time.monotonic() + wait_s
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"lock {path} busy for {wait_s}s")
                time.sleep(5)
        yield
    finally:
        os.close(fd)


@contextlib.contextmanager
def _already_held():
    yield


def serving_lock():
    """Hold the serving-GPU lock for the duration of the block.

    HIPEP_SERVING_LOCK_HELD=1 means the caller already holds it and taking it again would
    deadlock: as the bench step of the hip_ep serving adapter, bench_e2e.sh holds this exact lock
    for the whole leg (its `exec {SERVING_LOCK_FD}>`), and flock is per open file description, so a
    fresh open in this process would wait on it until the timeout.
    """
    if os.environ.get("HIPEP_SERVING_LOCK_HELD") == "1":
        return _already_held()
    return hold_lock(serving_lock_path(), lock_wait())


def _text(out):
    return out.decode(errors="replace") if isinstance(out, bytes) else out or ""


def run_logged(name, env, argv, home, log, extra=None, timeout=3600):
    """Run a package command under the serving lock, in <pkg>/lib, with its output in `log`.
    Raises, naming it `name`, if it exits non-zero or times out; the log holds what it printed."""
    with serving_lock():
        try:
            p = subprocess.run(argv, cwd=env.lib, env=pkg_env(env, home, extra), capture_output=True,
                               text=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired as e:
            with open(log, "w") as f:  # TimeoutExpired carries bytes even with text=True
                f.write(_text(e.stdout) + _text(e.stderr))
            raise RuntimeError(f"{name} timed out after {timeout}s; log: {log}") from None
    with open(log, "w") as f:
        f.write(p.stdout + p.stderr)
    if p.returncode != 0:
        raise RuntimeError(f"{name} exited {p.returncode}; log: {log}")
    return p


def fresh(path):
    """`path` with any earlier verdict removed, so a failed rerun never leaves one behind."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        os.remove(path)
    return path


def write_overlay(base, out, files):
    """An overlay for build_kernels.sh: `base` (an earlier accepted overlay) with `files` —
    (absolute source, path under the hip-ep tree) pairs — copied over it."""
    if base:
        shutil.copytree(base, out)
    else:
        os.makedirs(out, exist_ok=True)
    for src, rel in files:
        dst = os.path.join(out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)


def export_tree(src, dest, paths, overlay=None):
    """Copy `paths` as committed at the hip-ep checkout's HEAD (the release tag) into dest, then
    the candidate's `overlay` over it. Never the working tree: that is what the overlay is for,
    and build_kernels.sh starts a candidate's build the same way."""
    os.makedirs(dest, exist_ok=True)
    tar = subprocess.run(["git", "-C", src, "archive", "--format=tar", "HEAD", *paths],
                         capture_output=True, check=True).stdout
    subprocess.run(["tar", "x", "-C", dest], input=tar, check=True)
    if overlay:
        shutil.copytree(overlay, dest, dirs_exist_ok=True)


def autotune(op):
    """An op's autotune dir in the hip-ep tree: its update_lut.py, sweep sources and lut/."""
    return f"{K}/hip/autotune/{op}"


def product_command(build, obj):
    """The release build's compile command for one object, via `ninja -t commands`.
    The build dir is configured for one arch (build_kernels.sh), so it has one target."""
    dirs = glob.glob(os.path.join(build, K, "CMakeFiles", "custom_kernels_*.dir"))
    if len(dirs) != 1:
        raise RuntimeError(f"{build} has {len(dirs)} custom_kernels_<arch> targets; expected one")
    obj_dir = os.path.relpath(dirs[0], build)
    out = subprocess.run(["ninja", "-C", build, "-t", "commands", f"{obj_dir}/{obj}"],
                         capture_output=True, text=True, check=True).stdout
    return out.strip().splitlines()[-1]


def compile_flags(command):
    """(compiler, flags) of a compile command, without its includes, deps, input and output.
    A flag this does not know keeps its value: the only bare token dropped is the compile input
    (after -c, or last), so an unknown two-token flag cannot reach the compiler as half of itself."""
    argv = shlex.split(command)
    compiler, rest, flags = argv[0], argv[1:], []
    with_value = {"-o", "-MT", "-MF", "-isystem", "-x", "-I"}
    i = 0
    while i < len(rest):
        a = rest[i]
        if a in with_value:
            i += 2
            continue
        if a in ("-c", "-MD") or a.startswith("-I"):
            i += 1
            continue
        if not a.startswith("-") and (i == len(rest) - 1 or (i and rest[i - 1] == "-c")):
            i += 1  # the source file
            continue
        flags.append(a)
        i += 1
    return compiler, flags


def offload_arch(flags):
    """The --offload-arch= flag of a release compile command, which every HIP build has."""
    arch = [f for f in flags if f.startswith("--offload-arch=")]
    if len(arch) != 1:
        raise RuntimeError(f"expected one --offload-arch= in the release's compile flags, got {arch}")
    return arch[0]


def write_json(path, obj):
    """Write `obj` to `path` atomically, so a reader never sees half a verdict."""
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def kernel_lib(pkg):
    """The package's kernel library, lib/libcustom_kernels_<arch>.so (one per release build)."""
    libs = glob.glob(os.path.join(pkg, "lib", "libcustom_kernels_*.so"))
    if len(libs) != 1:
        raise RuntimeError(f"{pkg}/lib holds {len(libs)} libcustom_kernels_<arch>.so; expected one")
    return libs[0]


def pkg_info(pkg):
    return {"pkg": pkg, "kernel_lib_md5": md5(kernel_lib(pkg))}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
