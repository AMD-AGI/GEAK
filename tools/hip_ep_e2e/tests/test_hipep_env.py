#!/usr/bin/env python3
"""tools/hip_ep_e2e/hipep_env.py: machine paths come from the environment, each
package run gets its own HOME and temp dir, and a verdict file is written whole and
never outlives a failed rerun.

    python3 -m pytest tools/hip_ep_e2e/tests/test_hipep_env.py
"""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import bench  # noqa: E402
import hipep_env  # noqa: E402
import kprof  # noqa: E402
import parity  # noqa: E402

CMD = ("/opt/tr/bin/amdclang++  -DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1 -I/s/lib/Runtime/Kernels/include "
       "-I/b/schemas -isystem /b/_deps/llvm/include -isystem /opt/tr/include -O3 -DNDEBUG -std=c++17 "
       "--offload-arch=gfx11-generic -fPIC -Wno-ignored-attributes --offload-compress -MD -MT x.o "
       "-MF x.o.d -o x.o -x hip -c /s/lib/Runtime/Kernels/hip/matmul_nbits_kernel.hip")


def test_compile_flags_keep_codegen_drop_io():
    cc, flags = hipep_env.compile_flags(CMD)
    assert cc == "/opt/tr/bin/amdclang++"
    assert flags == ["-DUSE_PROF_API=1", "-D__HIP_PLATFORM_AMD__=1", "-O3", "-DNDEBUG",
                     "-std=c++17", "--offload-arch=gfx11-generic", "-fPIC",
                     "-Wno-ignored-attributes", "--offload-compress"]


def test_a_flag_we_do_not_know_keeps_its_value():
    # a release that adds -include/-Xclang must reach the sweep and the task whole, or they would
    # compile the kernel differently from the shipped library and call it the release's
    cc, flags = hipep_env.compile_flags(
        "cc -O3 -include prelude.h -Xclang -fno-x --offload-arch=gfx1151 -c /s/k.hip -o k.o")
    assert flags == ["-O3", "-include", "prelude.h", "-Xclang", "-fno-x", "--offload-arch=gfx1151"]


def test_the_offload_arch_must_be_there_and_be_one():
    assert hipep_env.offload_arch(["-O3", "--offload-arch=gfx1151"]) == "--offload-arch=gfx1151"
    for flags in (["-O3"], ["--offload-arch=gfx1151", "--offload-arch=gfx1201"]):
        with pytest.raises(RuntimeError, match="offload-arch"):
            hipep_env.offload_arch(flags)


def test_compile_commands_come_from_the_builds_one_kernel_target(tmp_path):
    objs = tmp_path / "lib" / "Runtime" / "Kernels" / "CMakeFiles"
    (objs / "custom_kernels_gfx1201.dir").mkdir(parents=True)
    (objs / "custom_kernels_gfx1151.dir").mkdir()
    with pytest.raises(RuntimeError, match="2 custom_kernels_<arch> targets"):
        hipep_env.product_command(str(tmp_path), "hip/k.hip.o")


def test_every_machine_path_is_required(monkeypatch):
    assert set(hipep_env.PATHS) == {"HIPEP_PKG", "HIPEP_THEROCK", "HIPEP_SYSROOT", "HIPEP_PY",
                                    "HIPEP_SRC", "HIPEP_BUILD"}
    for name in hipep_env.PATHS:
        monkeypatch.delenv(name, raising=False)
        with pytest.raises(SystemExit, match=f"{name} is not set"):
            hipep_env.require(name)
    monkeypatch.setenv("HIPEP_THEROCK", "/tr")
    with pytest.raises(SystemExit, match="HIPEP_SYSROOT is not set"):
        hipep_env.Env.from_environ("/pkg")
    monkeypatch.setenv("HIPEP_SYSROOT", "/s")
    with pytest.raises(SystemExit, match="HIPEP_PY is not set"):
        _ = hipep_env.Env.from_environ("/pkg").python


def test_a_failed_write_leaves_the_previous_verdict(tmp_path):
    path = tmp_path / "ab.json"
    hipep_env.write_json(str(path), {"accepted": True})
    with pytest.raises(TypeError):
        hipep_env.write_json(str(path), {"accepted": object()})
    assert path.read_text() == '{\n  "accepted": true\n}'


def test_package_comes_from_the_argument_or_the_environment(monkeypatch):
    monkeypatch.setenv("HIPEP_THEROCK", "/tr")
    monkeypatch.setenv("HIPEP_SYSROOT", "/s")
    monkeypatch.setenv("HIPEP_PKG", "/pkg/env")
    assert hipep_env.Env.from_environ().pkg == "/pkg/env"
    assert hipep_env.Env.from_environ("/pkg/arg").pkg == "/pkg/arg"


def test_runs_of_same_named_packages_do_not_share_a_home(tmp_path):
    a = hipep_env.pkg_home(str(tmp_path), "/run/lanes/0_tuning/pkg")
    b = hipep_env.pkg_home(str(tmp_path), "/run/lanes/1_kernel/pkg/")
    assert a != b
    assert os.path.basename(a).startswith("home-pkg-")
    assert a == hipep_env.pkg_home(str(tmp_path), "/run/lanes/0_tuning/pkg/")


def test_package_runs_get_their_own_home_and_temp_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HIPDNN_MATMUL_AUTOTUNE_MODE", "online")
    monkeypatch.setenv("LD_PRELOAD", "/x.so")
    env = hipep_env.Env(pkg="/p", therock="/tr", sysroot="/s")
    home = str(tmp_path / "home")
    e = hipep_env.pkg_env(env, home)
    assert e["HOME"] == home
    assert e["TMPDIR"] == os.path.join(home, "tmp") and os.path.isdir(e["TMPDIR"])
    assert e["THEROCK_DIST"] == "/tr"
    assert "HIPDNN_MATMUL_AUTOTUNE_MODE" not in e and "LD_PRELOAD" not in e


def test_the_kernel_library_is_the_one_the_package_ships(tmp_path):
    (tmp_path / "lib").mkdir()
    with pytest.raises(RuntimeError, match="expected one"):
        hipep_env.kernel_lib(str(tmp_path))
    (tmp_path / "lib" / "libcustom_kernels_gfx1201.so").write_bytes(b"k")
    assert hipep_env.kernel_lib(str(tmp_path)).endswith("lib/libcustom_kernels_gfx1201.so")


@pytest.mark.parametrize("tool, broken, argv, verdict", [
    (bench, "collect", ["ab", "--model", "m", "--base", "a", "--cand", "b"], "ab.json"),
    (parity, "dump", ["--model", "m", "--base", "a", "--cand", "b"], "parity.json"),
    (kprof, "record", ["record", "--model", "m", "--pkg", "p"], "heads.json"),
])
def test_a_failed_rerun_leaves_no_earlier_verdict(tmp_path, monkeypatch, tool, broken, argv, verdict):
    (tmp_path / verdict).write_text('{"accepted": true}')

    def fail(*args, **kwargs):
        raise RuntimeError("the tool exited 1")

    monkeypatch.setattr(hipep_env.Env, "from_environ", staticmethod(lambda pkg=None: pkg))
    monkeypatch.setattr(tool, broken, fail)
    monkeypatch.setattr(sys, "argv", ["tool", *argv, "--out", str(tmp_path)])
    with pytest.raises(RuntimeError):
        tool.main()
    assert not (tmp_path / verdict).exists(), "an earlier run's verdict survived a failed rerun"


def test_package_runs_wait_for_the_serving_lock(tmp_path, monkeypatch):
    import fcntl
    lock = tmp_path / "gpu.lock"
    monkeypatch.setenv("SERVING_GPU_LOCK", str(lock))
    monkeypatch.setenv("SERVING_LOCK_WAIT", "0")
    monkeypatch.setattr(hipep_env.subprocess, "run", lambda *a, **k: pytest.fail("ran without the lock"))
    env = hipep_env.Env(pkg=str(tmp_path), therock="/tr", sysroot="/s")
    with open(lock, "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(TimeoutError, match="busy"):
            hipep_env.run_logged("x", env, ["x"], str(tmp_path / "home"), str(tmp_path / "log"))


def test_a_run_that_times_out_leaves_its_log(tmp_path, monkeypatch):
    monkeypatch.setenv("SERVING_GPU_LOCK", str(tmp_path / "gpu.lock"))
    (tmp_path / "lib").mkdir()
    env = hipep_env.Env(pkg=str(tmp_path), therock="/tr", sysroot="/s")
    log = tmp_path / "run.log"
    with pytest.raises(RuntimeError, match=f"x timed out after 1s; log: {log}"):
        hipep_env.run_logged("x", env, ["bash", "-c", "echo started; echo warn >&2; sleep 30"],
                             str(tmp_path / "home"), str(log), timeout=1)
    assert log.read_text() == "started\nwarn\n"


# -- serving lock: the name, and not taking it twice ----------------------------

def test_serving_lock_name_tracks_the_gpu_set(monkeypatch):
    """bench_e2e.sh keys the lock by $GPU; a tool that pinned GPU 0 would serialize against the
    wrong card, or not at all."""
    monkeypatch.delenv("SERVING_GPU_LOCK", raising=False)
    monkeypatch.setenv("GPU", "2")
    assert hipep_env.serving_lock_path() == "/tmp/geak_serving_gpu_2.lock"
    monkeypatch.setenv("GPU", "0,1")
    assert hipep_env.serving_lock_path() == "/tmp/geak_serving_gpu_0_1.lock"
    monkeypatch.delenv("GPU", raising=False)
    assert hipep_env.serving_lock_path() == "/tmp/geak_serving_gpu_0.lock"


def test_serving_lock_is_a_noop_when_the_caller_holds_it(tmp_path, monkeypatch):
    """As the bench step of the hip_ep serving adapter the dispatcher already holds this lock, and
    flock is per open file description, so a second take in this process would block."""
    lock = str(tmp_path / "serving.lock")
    monkeypatch.setenv("SERVING_GPU_LOCK", lock)
    monkeypatch.setenv("SERVING_LOCK_WAIT", "1")
    with hipep_env.hold_lock(lock, 1):
        monkeypatch.setenv("HIPEP_SERVING_LOCK_HELD", "1")
        with hipep_env.serving_lock():
            pass
        monkeypatch.delenv("HIPEP_SERVING_LOCK_HELD")
        with pytest.raises(TimeoutError):
            with hipep_env.serving_lock():
                pass
