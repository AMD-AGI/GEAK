"""CPU regressions for gpu_lock.sh renderD resolution and idleness checks."""

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

GPU_LOCK = Path(__file__).resolve().parents[1] / "gpu_lock.sh"


def _extract_idle_helpers(dri: Path, drm: Path) -> str:
    source = GPU_LOCK.read_text(encoding="utf-8")
    render_fn = re.search(r"(?ms)^_render_node_for\(\).*?^}", source)
    idle_fn = re.search(r"(?ms)^_gpu_is_idle\(\).*?^}", source)
    assert render_fn and idle_fn, "missing idle helpers in gpu_lock.sh"
    body = render_fn.group() + "\n\n" + idle_fn.group()
    return body.replace("/dev/dri", str(dri)).replace("/sys/class/drm", str(drm))


class GpuLockIdleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="geak_gpu_lock_idle_")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dri = self.root / "dev_dri"
        self.drm = self.root / "sys_drm"
        self.dri.mkdir()
        self.drm.mkdir()
        self.helpers = _extract_idle_helpers(self.dri, self.drm)

    def add_render(self, minor: int, busy=0, vram_mb: int = 0, mounted: bool = True):
        name = f"renderD{minor}"
        if mounted:
            (self.dri / name).touch()
        dev = self.drm / name / "device"
        dev.mkdir(parents=True, exist_ok=True)
        if busy is not None:
            (dev / "gpu_busy_percent").write_text(f"{busy}\n", encoding="utf-8")
            (dev / "mem_info_vram_used").write_text(f"{vram_mb * 1048576}\n", encoding="utf-8")

    def call(self, snippet: str, extra_env=None):
        env = dict(os.environ)
        for key in ("ROCR_VISIBLE_DEVICES", "GEAK_GPU_RENDER_DEVICES",
                    "GEAK_GPU_MAX_BUSY_PCT", "GEAK_GPU_MAX_VRAM_MB"):
            env.pop(key, None)
        if extra_env:
            env.update(extra_env)
        script = f"set -euo pipefail\n{self.helpers}\n{snippet}\n"
        return subprocess.run(
            ["bash", "-c", script], env=env, text=True, capture_output=True, timeout=15, check=False,
        )

    def test_subset_container_checks_mounted_node_not_host_gpu0(self):
        # Host GPU 0 (renderD128) is busy; container only mounts idle renderD129.
        self.add_render(128, busy=100, vram_mb=27000, mounted=False)
        self.add_render(129, busy=0, vram_mb=64, mounted=True)
        r = self.call("_render_node_for 0")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "renderD129")
        self.assertEqual(self.call("_gpu_is_idle 0").returncode, 0)

    def test_subset_container_rejects_when_own_mounted_node_is_busy(self):
        # Host GPU 0 (renderD128) is idle, but container's renderD129 is busy.
        self.add_render(128, busy=0, vram_mb=0, mounted=False)
        self.add_render(129, busy=95, vram_mb=12000, mounted=True)
        self.assertNotEqual(self.call("_gpu_is_idle 0").returncode, 0)

    def test_non_stride_8_and_xcp_nodes(self):
        # Stride-1 host plus an XCP partition node without gpu_busy_percent.
        self.add_render(128, busy=0, vram_mb=0, mounted=True)
        self.add_render(129, busy=None, mounted=True)
        self.add_render(130, busy=90, vram_mb=8000, mounted=True)
        self.assertEqual(self.call("_render_node_for 0").stdout.strip(), "renderD128")
        self.assertEqual(self.call("_render_node_for 1").stdout.strip(), "renderD130")
        self.assertEqual(self.call("_gpu_is_idle 0").returncode, 0)
        self.assertNotEqual(self.call("_gpu_is_idle 1").returncode, 0)
        # Out-of-range index fails open instead of reporting false foreign work.
        self.assertEqual(self.call("_gpu_is_idle 5").returncode, 0)

    def test_explicit_geak_gpu_render_devices_takes_precedence(self):
        self.add_render(128, busy=100, vram_mb=20000, mounted=True)
        self.add_render(151, busy=0, vram_mb=0, mounted=True)
        r = self.call("_render_node_for 0", {"GEAK_GPU_RENDER_DEVICES": "/dev/dri/renderD151"})
        self.assertEqual(r.stdout.strip(), "renderD151")
        self.assertEqual(
            self.call("_gpu_is_idle 0", {"GEAK_GPU_RENDER_DEVICES": "renderD151"}).returncode, 0
        )
        self.assertNotEqual(
            self.call("_gpu_is_idle 0", {"GEAK_GPU_RENDER_DEVICES": "renderD128"}).returncode, 0
        )

    def test_inherited_rocr_visible_devices_mask(self):
        for i, minor in enumerate((128, 136, 144, 152, 160, 168)):
            self.add_render(minor, busy=100 if i < 4 else 0, vram_mb=0, mounted=True)
        r = self.call("_render_node_for 0", {"ROCR_VISIBLE_DEVICES": "4,5"})
        self.assertEqual(r.stdout.strip(), "renderD160")
        self.assertEqual(
            self.call("_gpu_is_idle 0", {"ROCR_VISIBLE_DEVICES": "4,5"}).returncode, 0
        )
        # Non-numeric UUID mask fails open rather than reading renderD128.
        self.assertEqual(
            self.call("_gpu_is_idle 0", {"ROCR_VISIBLE_DEVICES": "GPU-deadbeef"}).returncode, 0
        )

    def test_legacy_fallback_when_no_dev_dri_nodes(self):
        self.add_render(136, busy=100, vram_mb=10000, mounted=False)
        self.assertEqual(self.call("_render_node_for 1").stdout.strip(), "renderD136")
        self.assertNotEqual(self.call("_gpu_is_idle 1").returncode, 0)


if __name__ == "__main__":
    unittest.main()
