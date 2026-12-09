"""In-batch GPU telemetry for formal sessions.

Block-boundary health snapshots only see an idle GPU (132 MHz sclk, 0% use,
idle DPM fclk/mclk),
so they cannot explain a batch whose medians shift by 30% while it runs. This
sampler polls cheap amdgpu sysfs counters on a background thread *during* the
measured batch: own-GPU clock, power, temperature and busy%, plus the busy%
of every other GPU on the host (co-tenant load is the leading suspect for
whole-batch shifts).
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import statistics
import threading
import time
from typing import Callable

SYSFS_PCI = "/sys/bus/pci/devices"
SYSFS_DRM = "/sys/class/drm"


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8") as stream:
            return stream.read().strip()
    except OSError:
        return ""


def _number(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _device_dir(bdf: str, root: str = SYSFS_PCI) -> str:
    return os.path.join(root, str(bdf).strip().lower())


def _current_sclk_mhz(text: str) -> float | None:
    for line in text.splitlines():
        if line.rstrip().endswith("*"):
            match = re.search(r"(\d+)\s*Mhz", line, flags=re.IGNORECASE)
            if match:
                return float(match.group(1))
    return None


def read_sysfs_sample(bdf: str, *, pci_root: str = SYSFS_PCI,
                      drm_root: str = SYSFS_DRM) -> dict:
    device = _device_dir(bdf, pci_root)
    sample: dict = {
        "busy_pct": _number(_read(os.path.join(device, "gpu_busy_percent"))),
        "sclk_mhz": _current_sclk_mhz(
            _read(os.path.join(device, "pp_dpm_sclk"))),
        # Fabric / memory clock the batch actually runs at (DPM level marked
        # with '*'); the formal session compares their in-batch medians with
        # the A/A calibration's.
        "fclk_mhz": _current_sclk_mhz(
            _read(os.path.join(device, "pp_dpm_fclk"))),
        "mclk_mhz": _current_sclk_mhz(
            _read(os.path.join(device, "pp_dpm_mclk"))),
        "power_w": None,
        "temp_c": None,
    }
    for hwmon in sorted(glob.glob(os.path.join(device, "hwmon", "hwmon*"))):
        for name in ("power1_average", "power1_input"):
            microwatts = _number(_read(os.path.join(hwmon, name)))
            if microwatts is not None:
                sample["power_w"] = microwatts / 1e6
                break
        temps = [
            value / 1000.0 for value in (
                _number(_read(path))
                for path in sorted(glob.glob(os.path.join(hwmon, "temp*_input"))))
            if value is not None]
        if temps:
            sample["temp_c"] = max(temps)
    own = os.path.realpath(device)
    peers = []
    for card in sorted(glob.glob(os.path.join(drm_root, "card[0-9]*"))):
        if "-" in os.path.basename(card):
            continue
        peer_device = os.path.realpath(os.path.join(card, "device"))
        if peer_device == own:
            continue
        busy = _number(_read(os.path.join(peer_device, "gpu_busy_percent")))
        if busy is not None:
            peers.append(busy)
    sample["peer_busy_pct"] = peers
    return sample


def _stats(values: list[float]) -> dict | None:
    values = [float(v) for v in values if v is not None]
    if not values:
        return None
    return {
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
    }


def _active_sclk_mhz() -> float:
    try:
        return float(os.environ.get("GEAK_REALCAP_ACTIVE_SCLK_MHZ", "1000"))
    except ValueError:
        return 1000.0


def summarize(samples: list[dict], elapsed_s: float) -> dict:
    peer_max = [max(s["peer_busy_pct"]) for s in samples if s.get("peer_busy_pct")]
    peer_mean = [statistics.mean(s["peer_busy_pct"])
                 for s in samples if s.get("peer_busy_pct")]
    # A short replay keeps the GPU busy for a few percent of the batch; samples
    # in the idle gaps report whatever idle DPM level fclk/mclk sit at
    # (1300/900, 1550/1100 or 1800/1300 on MI300X), while every sample taken
    # with sclk up showed 1800/1300. Clocks the timed launches ran at are the
    # ones seen while the shader clock is up.
    threshold = _active_sclk_mhz()
    active = [s for s in samples
              if s.get("sclk_mhz") is not None and s["sclk_mhz"] >= threshold]
    return {
        "samples": len(samples),
        "active_samples": len(active),
        "active_sclk_threshold_mhz": threshold,
        "fclk_active_mhz": _stats([s.get("fclk_mhz") for s in active]),
        "mclk_active_mhz": _stats([s.get("mclk_mhz") for s in active]),
        "elapsed_s": round(elapsed_s, 3),
        "sclk_mhz": _stats([s.get("sclk_mhz") for s in samples]),
        "fclk_mhz": _stats([s.get("fclk_mhz") for s in samples]),
        "mclk_mhz": _stats([s.get("mclk_mhz") for s in samples]),
        "busy_pct": _stats([s.get("busy_pct") for s in samples]),
        "power_w": _stats([s.get("power_w") for s in samples]),
        "temp_c": _stats([s.get("temp_c") for s in samples]),
        "peer_busy_max_pct": max(peer_max) if peer_max else None,
        "peer_busy_mean_pct": (
            statistics.mean(peer_mean) if peer_mean else None),
    }


class BatchTelemetrySampler:
    """Background poller; ``stop()`` returns a compact per-batch summary."""

    def __init__(self, bdf: str, *, interval_s: float = 0.2,
                 read: Callable[[str], dict] = read_sysfs_sample,
                 clock: Callable[[], float] = time.monotonic,
                 max_samples: int = 20_000):
        self.bdf = bdf
        self.interval_s = max(0.01, float(interval_s))
        self._read = read
        self._clock = clock
        self._max_samples = max_samples
        self._samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = 0.0

    def _poll(self) -> None:
        while True:
            try:
                sample = self._read(self.bdf)
            except Exception:  # telemetry must never fail a formal session
                sample = None
            if sample is not None and len(self._samples) < self._max_samples:
                sample["t_s"] = round(self._clock() - self._started, 3)
                self._samples.append(sample)
            if self._stop.wait(self.interval_s):
                return

    def start(self) -> "BatchTelemetrySampler":
        self._started = self._clock()
        self._thread = threading.Thread(
            target=self._poll, name="realcap-telemetry", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, 5 * self.interval_s))
        return summarize(self._samples, self._clock() - self._started)


def numa_bind_prefix(bdf: str, *, pci_root: str = SYSFS_PCI,
                     which: Callable[[str], str | None] = shutil.which) -> list[str]:
    """``numactl`` prefix binding CPU and memory to the GPU's NUMA node."""
    node = _number(_read(os.path.join(_device_dir(bdf, pci_root), "numa_node")))
    numactl = which("numactl")
    if node is None or node < 0 or not numactl:
        return []
    node_id = str(int(node))
    return [numactl, f"--cpunodebind={node_id}", f"--membind={node_id}"]
