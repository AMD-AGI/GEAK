import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gpu_lock  # noqa: E402


def _health(own, others):
    cards = {"card0": {"GPU use (%)": str(own)}}
    for index, value in enumerate(others, start=1):
        cards[f"card{index}"] = {"GPU use (%)": str(value)}
    return cards


@pytest.fixture
def stub_gpu(monkeypatch):
    state = {"samples": [], "processes": []}

    def fake_smi(*_args):
        sample = state["samples"].pop(0) if len(state["samples"]) > 1 else state["samples"][0]
        return _health(*sample)

    monkeypatch.setattr(gpu_lock, "_device_identity",
                        lambda device=None: {"ordinal": 0, "uuid": "0x1", "bdf": ""})
    monkeypatch.setattr(gpu_lock, "_rocm_smi_json", fake_smi)
    monkeypatch.setattr(gpu_lock, "_kfd_processes", lambda identity: list(state["processes"]))
    monkeypatch.setattr(gpu_lock.time, "sleep", lambda _s: None)
    monkeypatch.setenv("GEAK_GPU_PREFLIGHT_INTERVAL", "0")
    return state


def test_node_wide_floor_is_not_contamination(stub_gpu):
    stub_gpu["samples"] = [(14, [12, 13, 15, 12])]
    snap = gpu_lock.gpu_snapshot(0)
    assert snap["common_mode_use_pct"] == 12
    assert snap["excess_use_pct"] == 2
    assert gpu_lock.preflight_gpu(0)["status"] == "healthy"


def test_load_above_floor_still_fails(stub_gpu, monkeypatch):
    monkeypatch.setenv("GEAK_GPU_LIVE_BUSY_WAIT_SECONDS", "0")
    stub_gpu["samples"] = [(40, [3, 4, 3])]
    with pytest.raises(gpu_lock.GpuPreflightError, match="live_busy"):
        gpu_lock.preflight_gpu(0)


def test_floor_is_capped(stub_gpu, monkeypatch):
    monkeypatch.setenv("GEAK_GPU_LIVE_BUSY_WAIT_SECONDS", "0")
    stub_gpu["samples"] = [(90, [90, 95, 100])]
    snap = gpu_lock.gpu_snapshot(0)
    assert snap["common_mode_use_pct"] == 20
    with pytest.raises(gpu_lock.GpuPreflightError):
        gpu_lock.preflight_gpu(0)


def test_transient_spike_is_waited_out(stub_gpu):
    stub_gpu["samples"] = [(30, [2, 2]), (25, [1, 1]), (3, [1, 1])]
    assert gpu_lock.preflight_gpu(0, samples=2)["status"] == "healthy"


def test_live_process_fails_without_waiting(stub_gpu):
    stub_gpu["samples"] = [(1, [1, 1])]
    stub_gpu["processes"] = [{"pid": 1, "name": "x", "pid_visible": True}]
    with pytest.raises(gpu_lock.GpuPreflightError, match="live_busy"):
        gpu_lock.preflight_gpu(0)


def test_absolute_gate_can_be_restored(stub_gpu, monkeypatch):
    monkeypatch.setenv("GEAK_GPU_COMMON_MODE_BUSY", "0")
    monkeypatch.setenv("GEAK_GPU_LIVE_BUSY_WAIT_SECONDS", "0")
    stub_gpu["samples"] = [(14, [12, 13])]
    with pytest.raises(gpu_lock.GpuPreflightError, match="live_busy"):
        gpu_lock.formal_health_snapshot(0)
