"""fw_port G-C1: ``MK_KEEP_RANK_LOGS=<dir>`` keeps every rank log of a RankPool / run_leg before its temp dir is
removed (failure and success); unset, nothing is written and the messages are unchanged. CPU only: stub ranks."""

import json
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str((Path(__file__).resolve().parents[1] / "scripts")))

import mp_harness as mp  # noqa: E402

LONG = "x" * 4000          # longer than the 1500-char tail of the failure message


def _leg_task(tmp, body):
    task = Path(tmp) / "task"
    task.mkdir()
    (task / "meta.json").write_text(json.dumps({"tp": 2}))
    (task / "mp_harness.py").write_text(textwrap.dedent('''
        import json, os, sys, time
        a = sys.argv
        out = a[a.index("--out") + 1]
        rank = int(os.environ["RANK"])
        ''') + textwrap.dedent(body))
    return str(task)


def _pool_task(tmp, body):
    task = Path(tmp) / "task"
    task.mkdir()
    (task / "meta.json").write_text(json.dumps({"tp": 2}))
    (task / "mp_harness.py").write_text(textwrap.dedent('''
        import json, os, sys
        a = sys.argv
        ctl, rank = a[a.index("--ctl") + 1], int(os.environ["RANK"])
        ''') + textwrap.dedent(body))
    return str(task)


class RunLegRetentionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.keep = os.path.join(self.tmp, "kept")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _env(self, keep=True):
        env = {k: v for k, v in os.environ.items() if k != mp.KEEP_RANK_LOGS_ENV}
        if keep:
            env[mp.KEEP_RANK_LOGS_ENV] = self.keep
        return mock.patch.dict(os.environ, env, clear=True)

    def test_failure_keeps_the_full_log_of_every_rank(self):
        task = _leg_task(self.tmp, f'''
            print("HEAD-{{}}".format(rank), flush=True)
            sys.stderr.write({LONG!r} + "\\n")
            if rank == 1:
                print("Traceback (most recent call last):\\n  File \\"x.py\\", line 1, in f\\nImportError: gone", flush=True)
                sys.exit(3)
            time.sleep(30)
            ''')
        with self._env():
            with self.assertRaisesRegex(RuntimeError, "rank 1 exited 3") as cm:
                mp.run_leg(task, "/ovl", "list", devices=["0", "1"], timeout=30)
        self.assertNotIn("HEAD-1", str(cm.exception), "the message keeps only the tail, as before")
        d = os.path.join(self.keep, "leg_list")
        self.assertEqual(sorted(os.listdir(d)), ["rank0.log", "rank1.log"])
        r1 = Path(d, "rank1.log").read_text()
        self.assertTrue(r1.startswith("HEAD-1"))
        self.assertIn(LONG, r1)
        self.assertIn("ImportError: gone", r1)
        self.assertIn("HEAD-0", Path(d, "rank0.log").read_text())

    def test_success_keeps_logs_and_a_second_leg_gets_its_own_dir(self):
        task = _leg_task(self.tmp, '''
            print("ok", rank, flush=True)
            json.dump({"rank": rank}, open(out, "w"))
            ''')
        with self._env():
            mp.run_leg(task, "/ovl", "list", devices=["0", "1"], timeout=30)
            mp.run_leg(task, "/ovl", "list", devices=["0", "1"], timeout=30)
        self.assertEqual(sorted(os.listdir(self.keep)), ["leg_list", "leg_list.2"])
        self.assertEqual(Path(self.keep, "leg_list.2", "rank1.log").read_text(), "ok 1\n")
        self.assertFalse(any(n.endswith(".json") for n in os.listdir(os.path.join(self.keep, "leg_list"))),
                         "only logs are kept, not the result files")

    def test_unset_writes_nothing_and_the_message_is_unchanged(self):
        task = _leg_task(self.tmp, '''
            print("boom", flush=True)
            sys.exit(2)
            ''')
        msgs = []
        for keep in (False, True):
            with self._env(keep):
                with self.assertRaises(RuntimeError) as cm:
                    mp.run_leg(task, "/ovl", "time", devices=["0", "1"], timeout=30)
            msgs.append(str(cm.exception).replace(task, "T"))
        self.assertEqual(msgs[0], msgs[1], "retention does not change the failure message")
        self.assertEqual(os.listdir(self.keep), ["leg_time"])
        with self._env(False):
            self.assertIsNone(mp.keep_rank_logs(self.tmp, "x"))

    def test_child_stderr_files_are_kept_too(self):
        task = _leg_task(self.tmp, '''
            d = os.path.dirname(out)
            open(os.path.join(d, "child%d.stderr" % rank), "w").write("child err %d\\n" % rank)
            open(os.path.join(d, "scratch.bin"), "w").write("not a log")
            json.dump({"rank": rank}, open(out, "w"))
            ''')
        with self._env():
            mp.run_leg(task, "/ovl", "list", devices=["0", "1"], timeout=30)
        names = sorted(os.listdir(os.path.join(self.keep, "leg_list")))
        self.assertEqual(names, ["child0.stderr", "child1.stderr", "rank0.log", "rank1.log"])

    def test_cap_keeps_both_ends(self):
        src = os.path.join(self.tmp, "src")
        os.makedirs(src)
        Path(src, "rank0.log").write_text("BEGIN" + "m" * 3000 + "END")
        with self._env():
            with mock.patch.dict(os.environ, {mp.KEEP_RANK_LOGS_MAX_ENV: str(1000 / (1024 * 1024))}):
                d = mp.keep_rank_logs(src, "pool/with:odd chars")
        self.assertEqual(os.path.basename(d), "pool_with_odd_chars")
        txt = Path(d, "rank0.log").read_text()
        self.assertTrue(txt.startswith("BEGIN") and txt.endswith("END"))
        self.assertIn("cut by MK_KEEP_RANK_LOGS_MAX_MB", txt)
        self.assertLess(len(txt), 1200)

    def test_copy_errors_are_swallowed(self):
        src = os.path.join(self.tmp, "src")
        os.makedirs(src)
        Path(src, "rank0.log").write_text("x")
        Path(self.tmp, "file").write_text("")
        with mock.patch.dict(os.environ, {mp.KEEP_RANK_LOGS_ENV: os.path.join(self.tmp, "file", "sub")}):
            self.assertIsNone(mp.keep_rank_logs(src, "p"))


    def test_bad_cap_never_fails_the_leg(self):
        # review fix: MK_KEEP_RANK_LOGS_MAX_MB=inf raised OverflowError out of close / run_leg's finally
        src = os.path.join(self.tmp, "src")
        os.makedirs(src)
        Path(src, "rank0.log").write_text("x")
        for bad in ("inf", "1e400", "nan", "abc"):
            with self._env():
                with mock.patch.dict(os.environ, {mp.KEEP_RANK_LOGS_MAX_ENV: bad}):
                    self.assertIsNone(mp.keep_rank_logs(src, "p" + bad), bad)
        task = _leg_task(self.tmp, '''
            json.dump({"rank": rank}, open(out, "w"))
            ''')
        with self._env():
            with mock.patch.dict(os.environ, {mp.KEEP_RANK_LOGS_MAX_ENV: "inf"}):
                res = mp.run_leg(task, "/ovl", "list", devices=["0", "1"], timeout=30)
        self.assertEqual([r["rank"] for r in res], [0, 1], "the leg's result, not an OverflowError")

class PoolRetentionTest(unittest.TestCase):
    def test_pool_failure_and_close_keep_logs_under_the_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            keep = os.path.join(tmp, "kept")
            task = _pool_task(tmp, f'''
                print("setup rank", rank, flush=True)
                sys.stderr.write({LONG!r} + "\\n")
                if rank == 1:
                    sys.exit(7)
                json.dump({{"rank": rank}}, open(os.path.join(ctl, f"rank{{rank}}.ready.json"), "w"))
                sys.stdin.read()
                ''')
            with mock.patch.dict(os.environ, {mp.KEEP_RANK_LOGS_ENV: keep}):
                pool = mp.RankPool(task, "/ovl", label="native", timeout=30, devices=["0", "1"])
                with self.assertRaisesRegex(RuntimeError, "pool native: setup; rank 1 exited 7"):
                    pool.wait_ready()
                pool.close(kill=True)      # a second close finds no dir: no second copy
            self.assertEqual(os.listdir(keep), ["native"])
            r1 = Path(keep, "native", "rank1.log").read_text()
            self.assertTrue(r1.startswith("setup rank 1"))
            self.assertIn(LONG, r1)

    def test_pool_success_keeps_logs_and_unset_keeps_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            keep = os.path.join(tmp, "kept")
            task = _pool_task(tmp, '''
                print("ready", rank, flush=True)
                json.dump({"rank": rank}, open(os.path.join(ctl, f"rank{rank}.ready.json"), "w"))
                sys.stdin.read()
                ''')
            env = {k: v for k, v in os.environ.items() if k != mp.KEEP_RANK_LOGS_ENV}
            with mock.patch.dict(os.environ, env, clear=True):
                with mp.RankPool(task, "/ovl", label="quiet", timeout=30, devices=["0", "1"]) as pool:
                    pool.wait_ready()
            self.assertFalse(os.path.exists(keep))
            with mock.patch.dict(os.environ, {mp.KEEP_RANK_LOGS_ENV: keep}):
                with mp.RankPool(task, "/ovl", label="p0", timeout=30, devices=["0", "1"]) as pool:
                    pool.wait_ready()
            self.assertEqual(Path(keep, "p0", "rank0.log").read_text(), "ready 0\n")


if __name__ == "__main__":
    unittest.main()
