"""Replay restore modes (KERNCAP_RESTORE_MODE=device|host) on a real capture.

An in-place kernel (``c[i] += a[i]``) makes restore observable: every replayed
launch must start from the captured state X, so after N restored launches the
output equals X + a, while ``--no-recopy`` accumulates X + N a. Both
restore modes must produce byte-identical outputs and report the mode they
actually used.
"""

import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from tests.integration.conftest import skip_no_gpu


INPLACE_KERNEL = """\
#include <cstdio>
#include <hip/hip_runtime.h>

__global__ void inplace_add(const float* a, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) c[idx] += a[idx];
}

int main() {
    const int N = 1 << 16;
    const size_t bytes = N * sizeof(float);
    float* h = new float[N];
    for (int i = 0; i < N; i++) h[i] = static_cast<float>(i);
    float *d_a, *d_c;
    hipMalloc(&d_a, bytes);
    hipMalloc(&d_c, bytes);
    hipMemcpy(d_a, h, bytes, hipMemcpyHostToDevice);
    hipMemcpy(d_c, h, bytes, hipMemcpyHostToDevice);
    inplace_add<<<N / 256, 256>>>(d_a, d_c, N);
    hipDeviceSynchronize();
    hipFree(d_a); hipFree(d_c);
    delete[] h;
    printf("inplace_add: done\\n");
    return 0;
}
"""


@pytest.fixture
def inplace_capture(tmp_path):
    if not shutil.which("hipcc"):
        pytest.skip("hipcc not available")
    src = tmp_path / "inplace.hip"
    src.write_text(INPLACE_KERNEL)
    binary = tmp_path / "inplace"
    build = subprocess.run(["hipcc", "-O2", "-o", str(binary), str(src)],
                           capture_output=True, text=True)
    if build.returncode:
        pytest.fail(f"hipcc failed:\n{build.stderr}")
    from kerncap.capturer import run_capture

    capture = tmp_path / "capture"
    run_capture(kernel_name="inplace_add", cmd=[str(binary)], output_dir=str(capture))
    probe = _replay(capture, ["--iterations", "1"])
    if probe.returncode == 0 and "restore_mode" not in json.loads(probe.stdout).get(
            "execution", {}):
        from kerncap import _get_replay_path

        pytest.skip(
            f"{_get_replay_path()} predates KERNCAP_RESTORE_MODE; rebuild kerncap "
            "or point KERNCAP_REPLAY_PATH at a current kerncap-replay")
    return capture


def _replay(capture, extra, **env_overrides):
    from kerncap import _get_replay_path

    env = dict(os.environ)
    env.pop("KERNCAP_RESTORE_MODE", None)
    env.pop("KERNCAP_RESTORE_FLUSH_BYTES", None)
    env.update(env_overrides)
    output = capture / "output"
    shutil.rmtree(output, ignore_errors=True)
    proc = subprocess.run(
        [_get_replay_path(), str(capture), *extra, "--dump-output", "--json"],
        capture_output=True, text=True, env=env, timeout=300)
    return proc


def _find(blob, expected):
    """Element offset of ``expected`` inside a region dump (buffers share regions)."""
    values = np.frombuffer(blob[: len(blob) - len(blob) % 4], np.float32)
    for start in np.where(values == expected[1])[0] - 1:
        if start >= 0 and np.array_equal(values[start:start + expected.size], expected):
            return int(start)
    return None


def _outputs(capture):
    out = {}
    for path in sorted((capture / "output").iterdir()):
        out[path.name] = path.read_bytes()
    return out


@skip_no_gpu
class TestRestoreModes:
    def test_modes_are_byte_identical_and_reported(self, inplace_capture):
        results = {}
        for mode in ("host", "device"):
            proc = _replay(inplace_capture, ["--iterations", "5"],
                           KERNCAP_RESTORE_MODE=mode)
            assert proc.returncode == 0, proc.stderr[-2000:]
            payload = json.loads(proc.stdout)
            execution = payload["execution"]
            assert execution["restore_requested_mode"] == mode
            assert execution["restore_mode"] == mode
            assert execution["restore_fallback_reason"] is None
            # Device mode defaults to a 512 MiB cache flush and a 2000 us idle
            # gap before each timed launch; host mode keeps the legacy path.
            if mode == "device":
                assert execution["restore_flush_bytes"] == 512 << 20
                assert execution["restore_idle_us"] == 2000
                assert execution["restore_idle_ratio"] == 2.0
                assert execution["restore_idle_applied_us_mean"] >= 2000
            else:
                assert execution["restore_flush_bytes"] == 0
                assert execution["restore_idle_us"] == 0
                assert execution["restore_idle_ratio"] == 0.0
            results[mode] = _outputs(inplace_capture)
        assert results["host"] == results["device"]

        # Every restored launch applies the kernel exactly once to the
        # captured state X (whatever the snapshot holds): Y = X + a. Without
        # restore, 5 launches accumulate: Z = X + 5 a.
        ramp = np.arange(1 << 16, dtype=np.float32)
        proc = _replay(inplace_capture, ["--iterations", "5", "--no-recopy"],
                       KERNCAP_RESTORE_MODE="device")
        assert proc.returncode == 0, proc.stderr[-2000:]
        accumulated = _outputs(inplace_capture)
        checked = 0
        for name, restored in results["device"].items():
            captured = (inplace_capture / "memory" / name).read_bytes()
            if restored == captured:
                continue
            x = np.frombuffer(captured[: len(captured) // 4 * 4], np.float32)
            y = np.frombuffer(restored[: len(restored) // 4 * 4], np.float32)
            z = np.frombuffer(accumulated[name][: len(restored) // 4 * 4], np.float32)
            offset = _find(restored, x[: ramp.size] + ramp) if x.size >= ramp.size else None
            assert offset == 0, f"{name}: restored output is not captured + a"
            assert np.array_equal(z[: ramp.size], x[: ramp.size] + 5 * ramp), (
                f"{name}: --no-recopy did not accumulate")
            assert np.array_equal(y[: ramp.size], x[: ramp.size] + ramp)
            checked += 1
        assert checked == 1, f"expected exactly one in-place output region, got {checked}"

    def test_default_is_device_and_flush_is_reported(self, inplace_capture):
        proc = _replay(inplace_capture, ["--iterations", "3"],
                       KERNCAP_RESTORE_FLUSH_BYTES="1M")
        assert proc.returncode == 0, proc.stderr[-2000:]
        execution = json.loads(proc.stdout)["execution"]
        assert execution["restore_mode"] == "device"
        assert execution["restore_flush_bytes"] == 1 << 20
        assert execution["restore_idle_us"] == 2000

    def test_device_fallback_is_explicit(self, inplace_capture):
        proc = _replay(inplace_capture, ["--iterations", "2"],
                       KERNCAP_RESTORE_TEST_FORCE_FALLBACK="1")
        assert proc.returncode == 0, proc.stderr[-2000:]
        execution = json.loads(proc.stdout)["execution"]
        assert execution["restore_requested_mode"] == "device"
        assert execution["restore_mode"] == "host"
        assert execution["restore_fallback_reason"]
        assert "falling back to host restore" in proc.stderr

    @pytest.mark.parametrize("variable,value", [
        ("KERNCAP_RESTORE_MODE", "gpu"),
        ("KERNCAP_RESTORE_FLUSH_BYTES", "12x"),
        ("KERNCAP_RESTORE_IDLE_US", "-5"),
        ("KERNCAP_RESTORE_IDLE_RATIO", "fast"),
    ])
    def test_invalid_settings_fail_closed(self, inplace_capture, variable, value):
        proc = _replay(inplace_capture, ["--iterations", "1"], **{variable: value})
        assert proc.returncode != 0
        assert variable in proc.stderr
