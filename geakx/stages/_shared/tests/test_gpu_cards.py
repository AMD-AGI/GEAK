"""CPU regressions for card leases shared by gpu_run.py, the scheduler and the UT broker."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SHARED = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SHARED))
import gpu_cards as C

# Three cards, the second not mounted here: KFD order is not the minor order.
RUN = '''import pathlib, sys
sys.path.insert(0, %r)
import gpu_cards as C, gpu_run
C.render_devices = lambda: [%r + '/renderD136', %r + '/renderD128', %r + '/renderD144']
C.SYS_DRM = pathlib.Path(%r)
sys.exit(gpu_run.main(sys.argv[1:]))
'''


class CardLeaseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='geak_gpu_cards_')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.locks = str(self.root / 'locks')
        self.dri = self.root / 'dri'
        self.dri.mkdir()
        for node in ('renderD136', 'renderD144'):
            (self.dri / node).touch()

    def gpu_run(self, *argv):
        script = RUN % (str(SHARED), str(self.dri), str(self.dri), str(self.dri), str(self.root / 'drm'))
        env = dict(os.environ, KERNEL_EXTRACT_LOCK_DIR=self.locks)
        for key in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES',
                    'GEAK_GPU_LOCKED_SET'):
            env.pop(key, None)
        return subprocess.run([sys.executable, '-c', script, *argv], env=env,
                              capture_output=True, text=True, timeout=60)

    def test_lease_is_all_or_nothing_and_skips_held_cards(self):
        held, fds = C.try_lease([1], 1, self.locks, lambda _: True)
        self.addCleanup(C.release, fds)
        C.note(held, self.locks, owner='optimize slot')
        self.assertEqual(C.try_lease([0, 1], 2, self.locks, lambda _: True), ([], []))
        cards, more = C.try_lease([0, 1, 2], 2, self.locks, lambda _: True)
        C.release(more)
        self.assertEqual(cards, [0, 2])
        self.assertEqual(C.holder(1, self.locks)['owner'], 'optimize slot')
        self.assertIsNone(C.holder(0, self.locks))

    @unittest.skipIf(os.geteuid() == 0, 'root reads every node')
    def test_cards_granted_to_other_jobs_keep_their_numbers(self):
        # A partial-node allocation (spur, 1230) may not read the other jobs' KFD nodes.
        topology = self.root / 'topology'
        for node, text in (('0', 'drm_render_minor 0\n'), ('2', None), ('8', 'drm_render_minor 176\n')):
            (topology / node).mkdir(parents=True)
            (topology / node / 'properties').write_text(text or 'drm_render_minor 128\n')
            if text is None:
                (topology / node / 'properties').chmod(0)
        self.assertEqual(C.render_devices(topology), [None, '/dev/dri/renderD176'])

    def test_command_sees_only_its_card_numbered_as_rocm_enumerates_it(self):
        out = self.gpu_run('--gpus', '2', '--', 'sh', '-c',
                           'echo $ROCR_VISIBLE_DEVICES $HIP_VISIBLE_DEVICES $GEAK_GPU_LOCKED_SET; exit 3')
        self.assertEqual(out.returncode, 3, out.stderr)
        self.assertEqual(out.stdout.split(), ['1', '0', '2'])   # card 2 is the second mounted node
        self.assertIsNone(C.holder(2, self.locks))              # returned when the command ended

    def test_unmounted_card_is_refused_and_a_held_card_is_not_shared(self):
        self.assertIn('not all reachable', self.gpu_run('--gpus', '1', '--', 'true').stderr)
        _, fds = C.try_lease([0, 2], 2, self.locks, lambda _: True)
        self.addCleanup(C.release, fds)
        self.assertEqual(self.gpu_run('--wait', '0', '--', 'true').returncode, 75)
        lines = self.gpu_run('status').stdout.splitlines()
        self.assertEqual(['free' in line for line in lines], [False, True, False])


if __name__ == '__main__':
    unittest.main()
