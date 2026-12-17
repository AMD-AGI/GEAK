"""CPU-only checks of mp_harness merging, integrity and leg supervision."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str((Path(__file__).resolve().parents[1] / "scripts")))

import mp_harness as mp  # noqa: E402


class MergeTest(unittest.TestCase):
    def test_time_is_the_slowest_rank_and_primed_is_all(self):
        r0 = {"cases": [{"sig": "m1", "ms": 1.0, "wall_ms": 2.0, "host_ms": 0.1, "primed": True}]}
        r1 = {"cases": [{"sig": "m1", "ms": 1.5, "wall_ms": 1.9, "host_ms": 0.3, "primed": False}]}
        (row,) = mp.merge_time([r0, r1])
        self.assertEqual((row["ms"], row["wall_ms"], row["host_ms"]), (1.5, 2.0, 0.3))
        self.assertIs(row["primed"], False)
        self.assertEqual(row["rank_ms"], [1.0, 1.5])

    def test_missing_receipt_on_any_rank_drops_primed(self):
        r0 = {"cases": [{"sig": "m1", "ms": 1.0, "primed": True}]}
        r1 = {"cases": [{"sig": "m1", "ms": 1.0}]}
        self.assertNotIn("primed", mp.merge_time([r0, r1])[0])

    def test_failed_timing_on_one_rank_is_a_failed_case(self):
        r0 = {"cases": [{"sig": "m1", "ms": 1.0}]}
        r1 = {"cases": [{"sig": "m1", "ms": None}]}
        self.assertIsNone(mp.merge_time([r0, r1])[0]["ms"])

    def test_rank_case_order_must_agree(self):
        with self.assertRaises(RuntimeError):
            mp.merge_time([{"cases": [{"sig": "a"}]}, {"cases": [{"sig": "b"}]}])

    def test_samples_take_the_slowest_rank_per_sample(self):
        # Medians per rank are 2 and 2; per-sample max is [3, 3, 2] -> median 3.
        r0 = {"cases": [{"sig": "m1", "ms": 2.0, "samples": [3.0, 1.0, 2.0]}]}
        r1 = {"cases": [{"sig": "m1", "ms": 2.0, "samples": [1.0, 3.0, 2.0]}]}
        (row,) = mp.merge_time([r0, r1])
        self.assertEqual(row["ms"], 3.0)
        self.assertNotIn("samples", row)

    def test_one_rank_falling_back_to_eager_is_rejected(self):
        r0 = {"cases": [{"sig": "m1", "ms": 1.0, "timer": "cuda_event_graph"}]}
        r1 = {"cases": [{"sig": "m1", "ms": 1.0, "timer": "cuda_event"}]}
        with self.assertRaises(RuntimeError):
            mp.merge_time([r0, r1])

    def test_correct_requires_every_rank(self):
        ok, inc, _ = mp.merge_correct([{"ok": True}, {"ok": False}])
        self.assertFalse(ok)
        ok, inc, _ = mp.merge_correct([{"ok": True}, {"ok": True}])
        self.assertTrue(ok)
        ok, inc, _ = mp.merge_correct([{"ok": False, "incomplete": "no replay"}, {"ok": True}])
        self.assertEqual(inc, ["no replay"])

    def test_baseline_noise_is_the_worst_finite_random_error(self):
        report = {"rank0": {"random": [{"max_rel_err": 0.001}, {"max_rel_err": None}],
                            "eager": [{"max_rel_err": 0.5}]},
                  "rank1": {"random": [{"max_rel_err": 0.003}]}}
        self.assertEqual(mp.baseline_noise(report), {"max_rel_err": 0.003, "cases": 2})
        self.assertEqual(mp.baseline_noise({}), {"max_rel_err": None, "cases": 0})


class _FakeHarness:
    """The two harness_lib names RefBook touches: ``correct`` and ``flatten_outputs``."""

    def __init__(self):
        self.correct = lambda out, ref, tol: (abs(out - ref) <= tol, abs(out - ref))

    @staticmethod
    def flatten_outputs(out):
        return []

    def check(self, call, cases, tol):
        """Shaped like harness_lib.check_correct_multi: one ``correct`` per case, in order."""
        per = [self.correct(call(c["args"]), c["ref"], tol) for c in cases]
        return all(ok for ok, _ in per), per


class RefBookTest(unittest.TestCase):
    @staticmethod
    def _self_ref_cases(call):
        # The pattern that made the candidate its own oracle: ref computed by calling the layer.
        return [{"args": x, "ref": call(x)} for x in (1.0, 2.0)]

    def _record(self, native):
        h = _FakeHarness()
        book = mp.RefBook(h)
        ok, _ = book.wrap("eager", h.check)(native, self._self_ref_cases(native), 0.01)
        self.assertTrue(ok)
        return book.dump()

    def test_candidate_is_judged_against_the_native_leg_not_its_own_ref(self):
        native, wrong = (lambda x: 2.0 * x), (lambda x: 2.0 * x + 1.0)
        recorded = self._record(native)
        self.assertEqual(recorded["eager"], [2.0, 4.0])
        h = _FakeHarness()
        book = mp.RefBook(h, recorded)
        ok, per = book.wrap("eager", h.check)(wrong, self._self_ref_cases(wrong), 0.01)
        self.assertFalse(ok, per)
        self.assertEqual(book.mismatches(), [])
        book = mp.RefBook(h, recorded)
        ok, _ = book.wrap("eager", h.check)(native, self._self_ref_cases(native), 0.01)
        self.assertTrue(ok)

    def test_correct_is_restored_after_the_check(self):
        h = _FakeHarness()
        orig = h.correct
        mp.RefBook(h).wrap("eager", h.check)(lambda x: x, [{"args": 1.0, "ref": 1.0}], 0.01)
        self.assertIs(h.correct, orig)

    def test_a_different_number_of_comparisons_is_reported(self):
        recorded = self._record(lambda x: x)
        h = _FakeHarness()
        book = mp.RefBook(h, recorded)
        book.wrap("eager", h.check)(lambda x: x, [{"args": 1.0, "ref": 1.0}], 0.01)
        self.assertEqual(len(book.mismatches()), 1)
        self.assertIn("eager", book.mismatches()[0])

    def test_extra_comparisons_beyond_the_recording_fail(self):
        h = _FakeHarness()
        book = mp.RefBook(h, {"eager": [1.0]})
        ok, per = book.wrap("eager", h.check)(lambda x: x, [{"args": 1.0, "ref": 1.0}] * 2, 0.01)
        self.assertFalse(ok, per)


class SequenceCheckTest(unittest.TestCase):
    """mp_harness.check_correct_sequence: harness_lib's sequence check plus a per-case ``tol``."""

    def test_a_case_tol_overrides_the_layer_tol(self):
        h = _FakeHarness()
        cases = [{"args": 1.0, "ref": 1.05, "sig": "a"}, {"args": 1.0, "ref": 1.05, "sig": "f", "tol": 0.1}]
        ok, per = mp.check_correct_sequence(h, lambda x: x, cases, 0.01)
        self.assertFalse(ok)
        self.assertEqual([c["correct"] for c in per], [False, True])
        self.assertEqual([c["case"] for c in per], ["seq[0]:a", "seq[1]:f"])
        self.assertNotIn("tol", per[0])
        self.assertEqual(per[1]["tol"], 0.1)

    def test_outputs_are_all_taken_before_any_comparison(self):
        order = []
        h = _FakeHarness()
        inner = h.correct
        h.correct = lambda out, ref, tol: (order.append("cmp"), inner(out, ref, tol))[1]
        ok, _ = mp.check_correct_sequence(h, lambda x: (order.append("call"), x)[1],
                                          [{"args": 1.0, "ref": 1.0}] * 2, 0.01)
        self.assertTrue(ok)
        self.assertEqual(order, ["call", "call", "cmp", "cmp"])

    def test_through_the_refbook_the_native_recording_is_the_reference(self):
        h = _FakeHarness()
        book = mp.RefBook(h)
        cases = [{"args": 1.0, "ref": None}, {"args": 2.0, "ref": None, "tol": 0.5}]
        check = book.wrap("sequence", lambda *a: mp.check_correct_sequence(h, *a))
        self.assertTrue(check(lambda x: 2.0 * x, cases, 0.01)[0])
        cand = mp.RefBook(h, book.dump())
        check = cand.wrap("sequence", lambda *a: mp.check_correct_sequence(h, *a))
        ok, per = check(lambda x: 2.0 * x + 0.3, cases, 0.01)
        self.assertFalse(ok)
        self.assertEqual([c["correct"] for c in per], [False, True])     # the second case's own tol 0.5
        self.assertEqual(cand.mismatches(), [])


try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class CorrectKvCacheTest(unittest.TestCase):
    """mp_harness.correct_kv_cache: the KV-write check of the fresh steps, in fp8 codes."""

    F8 = "fp8_e4m3fnuz"

    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.seed = torch.randn(4, 320, generator=g).to(torch.float8_e4m3fnuz).float()
        self.vals = torch.randn(320, generator=g) * 0.5

    def _write(self, vals):
        c = self.seed.clone()
        c[2] = vals.to(torch.float8_e4m3fnuz).float()
        return c

    def _check(self, cand_vals, native_vals=None):
        native = self._write(self.vals if native_vals is None else native_vals)
        return mp.correct_kv_cache((self._write(cand_vals), self.seed), (native, self.seed), self.F8)

    def test_same_write_passes(self):
        ok, frac, _ = self._check(self.vals)
        self.assertTrue(ok)
        self.assertEqual(frac, 0.0)

    def test_bf16_level_noise_is_one_code(self):
        g = torch.Generator().manual_seed(1)
        ok, frac, note = self._check(self.vals * (1 + 0.004 * torch.randn(320, generator=g)))
        self.assertTrue(ok, note)
        self.assertGreater(frac, 0.0)

    def test_near_zero_entries_get_the_rms_floor(self):
        v = self.vals.clone()
        v[:8] = 0.003
        w = v.clone()
        w[:8] = 0.006                     # several fp8 codes apart, but ~1% of rms
        self.assertTrue(self._check(w, v)[0])

    def test_wrong_value_scale_fails(self):
        ok, _, note = self._check(self.vals * 1.5)
        self.assertFalse(ok)
        self.assertIn("more than one", note)

    def test_skipped_write_fails(self):
        native = self._write(self.vals)
        ok, _, _ = mp.correct_kv_cache((self.seed.clone(), self.seed), (native, self.seed), self.F8)
        self.assertFalse(ok)

    def test_stray_write_fails(self):
        cand = self._write(self.vals)
        cand[0] = cand[0] * 2 + 1
        ok, _, _ = mp.correct_kv_cache((cand, self.seed), (self._write(self.vals), self.seed), self.F8)
        self.assertFalse(ok)

    def test_budgets_unchanged(self):
        self.assertEqual(mp.KV_FORMATS, {"fp8_e4m3fnuz": (3, -7), "fp8_e4m3fn": (3, -6), "bf16": (7, -126)})
        self.assertEqual((mp.KV_WRITE_MAX_FAR, mp.KV_WRITE_MAX_DIFFER, mp.KV_WRITE_ABS_FLOOR),
                         (0.01, 0.25, 2.0 ** -5))
        self.assertEqual(mp._PACKED_KV_FORMATS["fp8"], mp.KV_FORMATS["fp8_e4m3fnuz"])
        self.assertEqual((mp._PACKED_MAX_FAR, mp._PACKED_MAX_DIFFER, mp._PACKED_ABS_FLOOR),
                         (mp.KV_WRITE_MAX_FAR, mp.KV_WRITE_MAX_DIFFER, mp.KV_WRITE_ABS_FLOOR))


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class CheckKvWriteTest(unittest.TestCase):
    """mp_harness.check_kv_write through the RefBook: the native leg records the cache it left, the
    candidate leg is compared against that record (``KV_CHECK.correct_kv_cache`` swapped per call)."""

    def setUp(self):
        self.seed = torch.zeros(2, 64)
        self.native = torch.linspace(0.5, 1.5, 64).to(torch.bfloat16).float()

    def _leg(self, vals):
        state = {"cache": self.seed.clone()}

        def call(args):
            if vals is not None:
                state["cache"][1] = vals

        return call, (lambda args: state["cache"].clone())

    def _run(self, book, vals):
        call, written = self._leg(vals)
        check = book.wrap("kv_write", mp.check_kv_write, attr="correct_kv_cache", owner=mp.KV_CHECK)
        return check(call, [{"sig": "s0", "args": None, "seed": self.seed}], written, "bf16")

    def test_native_records_candidate_is_judged_against_it(self):
        h = _FakeHarness()
        book = mp.RefBook(h)
        ok, per = self._run(book, self.native)
        self.assertTrue(ok)
        self.assertEqual(per[0]["case"], "kv_write[0]:s0")
        self.assertIsNone(per[0]["max_rel_err"])
        self.assertIs(mp.KV_CHECK.correct_kv_cache, mp.correct_kv_cache)    # restored
        rec = book.dump()
        self.assertEqual(len(rec["kv_write"]), 1)
        self.assertTrue(self._run(mp.RefBook(h, rec), self.native)[0])
        cand = mp.RefBook(h, rec)
        ok, per = self._run(cand, None)                                      # write skipped
        self.assertFalse(ok)
        self.assertEqual(cand.mismatches(), [])
        self.assertFalse(self._run(mp.RefBook(h, rec), self.native * 1.5)[0])
        self.assertIs(mp.KV_CHECK.correct_kv_cache, mp.correct_kv_cache)

    def test_multi_cache_path_restores_the_comparison(self):
        h = _FakeHarness()
        state = {"a": self.seed.clone()}

        def call(args):
            state["a"][0] = self.native

        ok, per = mp.check_kv_write_caches_book(h, mp.RefBook(h), call,
                                                [{"sig": "s", "args": None, "seed": {"a": self.seed}}],
                                                lambda args: {"a": state["a"].clone()}, {"a": "fp32"})
        self.assertTrue(ok, per)
        self.assertEqual(per[0]["case"], "kv_write:a[0]:s")
        self.assertIs(mp.KV_CHECK.correct_kv_cache, mp.correct_kv_cache)


class UtModeTest(unittest.TestCase):
    def test_only_lite_tasks_run(self):
        self.assertIsNone(mp.ut_mode_error({"ut_mode": "lite"}))
        for meta in ({}, {"ut_mode": "dump"}, None):
            err = mp.ut_mode_error(meta)
            self.assertIn("development tree", err)
            self.assertIn("monokernel_workflow_ut-lite", err)

    def test_main_rejects_a_dump_task_before_any_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = Path(tmp) / "task"
            task.mkdir()
            (task / "meta.json").write_text(json.dumps({"tp": 1, "integrity": {"cases.py": "0" * 64}}))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                code = mp.main(str(task), [])
            printed = out.getvalue()
            self.assertEqual(code, mp.EXIT_ENV)
            self.assertIn("UT_MODE: FAIL", printed)
            self.assertNotIn("INTEGRITY", printed)
            # a stage task is judged by its layer task's meta
            layer = Path(tmp) / "layer"
            layer.mkdir()
            (layer / "meta.json").write_text(json.dumps({"ut_mode": "dump"}))
            (task / "meta.json").write_text(json.dumps({"tp": 1, "ut_mode": "lite", "layer_task": str(layer)}))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(mp.main(str(task), []), mp.EXIT_ENV)
            self.assertIn("ut_mode is dump", out.getvalue())


class ValidationModeTest(unittest.TestCase):
    def test_modes_and_gate_flags(self):
        def modes(argv):
            return mp.parse_args(argv)[1:]
        self.assertEqual(modes(["--validation-mode", "correctness"]), (True, False))
        self.assertEqual(modes(["--validation-mode", "performance"]), (True, True))
        self.assertEqual(modes([]), (True, True))                      # performance = a bare run
        self.assertEqual(modes(["--correctness"]), (True, False))
        self.assertEqual(modes(["--benchmark"]), (False, True))
        self.assertEqual(mp.parse_args(["--validation-mode", "correctness", "--seed", "3"])[0].seed, 3)

    def test_validation_mode_with_a_gate_flag_or_a_bad_value_is_refused(self):
        for argv in (["--validation-mode", "correctness", "--correctness"],
                     ["--validation-mode", "performance", "--benchmark"],
                     ["--validation-mode", "both"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as cm:
                mp.parse_args(argv)
            self.assertEqual(cm.exception.code, 2, argv)

    def test_main_refuses_the_combination_before_reading_the_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()) as out, \
                    self.assertRaises(SystemExit):
                mp.main(tmp, ["--validation-mode", "correctness", "--benchmark"])
            self.assertEqual(out.getvalue(), "")


class IntegrityTest(unittest.TestCase):
    def test_file_and_tree_anchors(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = Path(tmp)
            (task / "cases.py").write_text("x = 1\n")
            (task / "reference_io").mkdir()
            (task / "reference_io" / "rank0.pt").write_bytes(b"abc")
            meta = {"integrity": {"cases.py": mp.sha256_file(task / "cases.py"),
                                  "reference_io": mp.sha256_tree(task / "reference_io")}}
            self.assertEqual(mp.verify_integrity(str(task), meta), [])
            (task / "reference_io" / "rank1.pt").write_bytes(b"new")
            (task / "cases.py").write_text("x = 2\n")
            bad = mp.verify_integrity(str(task), meta)
            self.assertEqual(len(bad), 2, bad)
            os.remove(task / "cases.py")
            self.assertIn("cases.py: missing", mp.verify_integrity(str(task), meta))

    def test_hash_cache(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"MK_HASH_CACHE": tmp + "/c"}):
            big = Path(tmp) / "w"
            big.mkdir()
            blob = big / "rank0.pt"
            blob.write_bytes(b"a" * mp.HASH_CACHE_MIN_BYTES)
            want = mp.sha256_tree(big)
            calls = []
            real = mp.sha256_tree

            def counting(p):
                calls.append(p)
                return real(p)

            with mock.patch.object(mp, "sha256_tree", counting):
                self.assertEqual(mp.sha256_path(big, cache=True), want)
                self.assertEqual(mp.sha256_path(big, cache=True), want)
                self.assertEqual(len(calls), 2, "a just-written file is racy: rehashed")
                old = time.time_ns() - 10 * mp._RACY_NS
                os.utime(blob, ns=(old, old))
                mp.sha256_path(big, cache=True)
                self.assertEqual(mp.sha256_path(big, cache=True), want)
                self.assertEqual(len(calls), 3, "settled + unchanged stat: cache hit")
                with open(blob, "r+b") as fh:
                    fh.write(b"b")
                os.utime(blob, ns=(old, old))
                self.assertNotEqual(mp.sha256_path(big, cache=True), want, "ctime changed: rehashed")
            small = Path(tmp) / "cases.py"
            small.write_text("x = 1\n")
            os.utime(small, ns=(old, old))
            mp.sha256_path(small, cache=True)
            small.write_text("x = 2\n")
            os.utime(small, ns=(old, old))
            self.assertEqual(mp.sha256_path(small, cache=True), mp.sha256_file(small), "small files never cached")


def _alive(pid):
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


class SupervisionTest(unittest.TestCase):
    """run_leg with a stub task whose 'rank' processes are plain python."""

    def _task(self, tmp, body):
        task = Path(tmp)
        (task / "meta.json").write_text(json.dumps({"tp": 3}))
        stub = textwrap.dedent('''
            import json, os, sys, time
            a = sys.argv
            out = a[a.index("--out") + 1]
            rank = int(os.environ["RANK"])
            ''') + textwrap.dedent(body)
        (task / "mp_harness.py").write_text(stub)
        return str(task)

    def test_results_in_rank_order_with_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = self._task(tmp, '''
                json.dump({"rank": rank, "world": os.environ["WORLD_SIZE"],
                           "vis": os.environ["HIP_VISIBLE_DEVICES"],
                           "pp": os.environ["PYTHONPATH"].split(os.pathsep)[0]}, open(out, "w"))
                ''')
            res = mp.run_leg(task, "/ovl", "list", devices=["4", "5", "6"], timeout=30)
            self.assertEqual([r["rank"] for r in res], [0, 1, 2])
            self.assertEqual({r["world"] for r in res}, {"3"})
            self.assertEqual({r["vis"] for r in res}, {"4,5,6"})
            self.assertEqual({r["pp"] for r in res}, {"/ovl"})
            self.assertFalse([p for p in Path(task).iterdir() if p.name.startswith("mk_list_")])

    def test_regime_env_reaches_every_rank_over_the_shell(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = self._task(tmp, '''
                json.dump({"aiter": os.environ.get("MK_T_AITER"), "q": os.environ.get("MK_T_Q")}, open(out, "w"))
                ''')
            meta = json.loads((Path(task) / "meta.json").read_text())
            meta["regime"] = {"env": {"MK_T_AITER": "1", "MK_T_Q": 4}}
            (Path(task) / "meta.json").write_text(json.dumps(meta))
            os.environ["MK_T_AITER"] = "0"
            try:
                res = mp.run_leg(task, "/ovl", "list", devices=["0", "1", "2"], timeout=30)
            finally:
                os.environ.pop("MK_T_AITER", None)
            self.assertEqual(res, [{"aiter": "1", "q": "4"}] * 3)
        self.assertEqual(mp.regime_env({"regime": {"deploy_env": {"A": "1"}}}), {"A": "1"})
        self.assertEqual(mp.regime_env({}), {})

    @unittest.skipIf(sys.version_info < (3, 11), "PYTHONSAFEPATH needs Python >= 3.11")
    def test_leg_keeps_the_task_dir_off_sys_path_for_python_m_children(self):
        # P6 (the N2 freeze on the new vLLM image): a cold modelinfos cache spawns `python -m
        # vllm.model_executor.models.registry` from a rank in the task dir; `-m` put the cwd first on
        # sys.path and torch's `import unittest.mock` found the task's unittest.py ("Model architectures
        # [...] failed to be inspected"). The rank itself still loads its siblings by path.
        with tempfile.TemporaryDirectory() as tmp:
            task = self._task(tmp, '''
                import subprocess
                here = os.path.dirname(os.path.abspath(__file__))
                r = subprocess.run([sys.executable, "-m", "json.tool", "--help"], cwd=here, capture_output=True)
                m = subprocess.run([sys.executable, "-c", "import unittest.mock"], cwd=here, capture_output=True)
                json.dump({"safe": os.environ.get("PYTHONSAFEPATH"), "m": r.returncode, "c": m.returncode,
                           "err": (r.stderr + m.stderr).decode()[-400:]}, open(out, "w"))
                ''')
            # guarded: imported as `unittest` by an unsafe child it does nothing (no recursion)
            (Path(task) / "unittest.py").write_text("raise ImportError('the task unittest.py shadowed the stdlib')\n")
            res = mp.run_leg(task, "/ovl", "list", devices=["0", "1", "2"], timeout=60)
            self.assertEqual([(r["safe"], r["m"], r["c"]) for r in res], [("1", 0, 0)] * 3, res)
        self.assertEqual(mp._leg_env({"tp": 1}, "/ovl", devices=["0"])[1]["PYTHONSAFEPATH"], "1")

    def test_concurrent_pools_get_an_ipc_exportable_allreduce_pool(self):
        # A live MiMo run: concurrent control pools failed hipIpcGetMemHandle in aiter's all-reduce.
        saved = os.environ.pop("AITER_CUSTOM_AR_RAW_INPUT_POOL", None)
        try:
            self.assertEqual(mp._leg_env({"tp": 1}, "/ovl", devices=["0"])[1]["AITER_CUSTOM_AR_RAW_INPUT_POOL"], "1")
            meta = {"tp": 1, "regime": {"env": {"AITER_CUSTOM_AR_RAW_INPUT_POOL": "0"}}}
            self.assertEqual(mp._leg_env(meta, "/ovl", devices=["0"])[1]["AITER_CUSTOM_AR_RAW_INPUT_POOL"], "0")
        finally:
            if saved is not None:
                os.environ["AITER_CUSTOM_AR_RAW_INPUT_POOL"] = saved

    def test_one_failing_rank_kills_the_hung_peers_promptly(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = self._task(tmp, '''
                if rank == 1:
                    print("rank1 boom", flush=True); sys.exit(5)
                time.sleep(60)
                ''')
            t0 = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "rank 1 exited 5"):
                mp.run_leg(task, "/ovl", "time", devices=["0", "1", "2"], timeout=60)
            self.assertLess(time.monotonic() - t0, 15)

    def test_timeout_kills_everyone(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = self._task(tmp, "time.sleep(60)\n")
            t0 = time.monotonic()
            with self.assertRaises(TimeoutError):
                mp.run_leg(task, "/ovl", "time", devices=["0", "1", "2"], timeout=1)
            self.assertLess(time.monotonic() - t0, 15)

    def test_children_of_a_rank_that_already_exited_are_killed(self):
        # A live MiMo run: a rank died under rocprofv3, its resource_tracker child stayed in the
        # rank's process group, orphaned, and wrote the rank log until the disk was full.
        with tempfile.TemporaryDirectory() as tmp:
            pids = Path(tmp) / "orphans"
            task = self._task(tmp, f'''
                import subprocess
                c = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
                open({str(pids)!r}, "a").write(f"{{c.pid}}\\n")
                json.dump({{"rank": rank}}, open(out, "w"))
                ''')
            mp.run_leg(task, "/ovl", "list", devices=["0", "1", "2"], timeout=30)
            orphans = [int(p) for p in pids.read_text().split()]
            self.assertEqual(len(orphans), 3)
            deadline = time.monotonic() + 10
            while any(_alive(p) for p in orphans) and time.monotonic() < deadline:
                time.sleep(0.05)
            left = [p for p in orphans if _alive(p)]
            for p in left:
                os.kill(p, 9)
            self.assertEqual(left, [], "a child of an exited rank outlived the leg")

    @unittest.skipUnless(sys.platform.startswith("linux"), "RLIMIT_FSIZE")
    def test_rank_file_size_cap_reaches_its_children(self):
        scripts = str(Path(mp.__file__).resolve().parent)
        with tempfile.TemporaryDirectory() as tmp:
            body = textwrap.dedent(f'''
                import subprocess, sys
                sys.path.insert(0, {scripts!r})
                import mp_harness as mp
                mp._cap_file_size()
                child = "f = open(sys.argv[1], 'wb')\\ntry:\\n    f.write(b'x' * (3 << 20)); f.flush()\\nexcept OSError as e:\\n    print(e.errno)"
                print(subprocess.run([sys.executable, "-c", "import sys\\n" + child, sys.argv[1]],
                                     capture_output=True, text=True).stdout.strip())
                ''')
            for mb, want in (("1", 1 << 20), ("0", 3 << 20)):
                path = os.path.join(tmp, f"log_{mb}")
                r = subprocess.run([sys.executable, "-c", body, path], capture_output=True, text=True,
                                   env=dict(os.environ, **{mp.RANK_MAX_FILE_ENV: mb}))
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(os.path.getsize(path), want, f"cap {mb} MB")
                if mb == "1":
                    self.assertEqual(r.stdout.strip(), "27", "EFBIG past the cap, not a killed child")

    @unittest.skipUnless(sys.platform.startswith("linux"), "RLIMIT_FSIZE")
    def test_a_save_cut_at_the_file_size_cap_names_the_cap_and_its_setting(self):
        # handback check --gpu, width-2 fallback: each rank's refs file needed 48.5 GB under MK_RANK_MAX_FILE_MB=32768;
        # torch.save failed with "inline_container.cc ... unexpected pos" and nothing named the cap.
        scripts = str(Path(mp.__file__).resolve().parent)
        body = textwrap.dedent(f'''
            import os, sys, types
            sys.path.insert(0, {scripts!r})
            import mp_harness as mp
            mp._cap_file_size()
            def save(obj, path):                      # torch.save's shape of failure: a RuntimeError, the file cut
                with open(path, "wb") as fh:
                    try:
                        fh.write(obj); fh.flush()
                    except OSError:
                        raise RuntimeError("[enforce fail at inline_container.cc:672] . unexpected pos 1048000 vs 1047896")
            def missing(obj, path):
                raise RuntimeError("Parent directory does not exist")
            for fn, arg in ((save, sys.argv[1]), (missing, sys.argv[1] + ".none"), (missing, sys.argv[2])):
                try:
                    mp._save_capped(types.SimpleNamespace(save=fn), b"x" * int(sys.argv[3]), arg)
                    print("SAVED")
                except Exception as e:
                    print(f"{{type(e).__name__}}: {{e}} | cause={{type(e.__cause__).__name__}}")
            ''')
        with tempfile.TemporaryDirectory() as tmp:
            path, small = os.path.join(tmp, "_baseline_random.refs.rank0.pt"), os.path.join(tmp, "small.pt")
            with open(small, "wb") as fh:
                fh.write(b"y" * 10)

            def lines(mb, nbytes):
                env = {k: v for k, v in os.environ.items() if k != mp.RANK_MAX_FILE_ENV}
                if mb is not None:
                    env[mp.RANK_MAX_FILE_ENV] = mb
                r = subprocess.run([sys.executable, "-c", body, path, small, str(nbytes)], capture_output=True,
                                   text=True, env=env)
                self.assertEqual(r.returncode, 0, r.stderr)
                return r.stdout.splitlines()

            cut, gone, other = lines("1", 3 << 20)
            self.assertEqual(os.path.getsize(path), 1 << 20, "the cap is what it was")
            self.assertTrue(cut.startswith("RuntimeError: MK_RANK_MAX_FILE_MB cap reached: the per-file size cap of this "
                                           "rank is 1 MB (MK_RANK_MAX_FILE_MB=1; RLIMIT_FSIZE 1048576 bytes)"), cut)
            for part in (f"the write of {path} stopped there (1048576 bytes written)", "Raise MK_RANK_MAX_FILE_MB (MB; "
                         "0 = no cap) and rerun", "(RuntimeError: [enforce fail at inline_container.cc:672] . unexpected "
                         "pos 1048000 vs 1047896)", "cause=RuntimeError"):
                self.assertIn(part, cut)
            self.assertNotIn("\n", cut)
            self.assertEqual(mp._rank_error(f"Traceback (most recent call last):\n  File x\n{cut.split(' | ')[0]}\n"),
                             cut.split(" | ")[0][:800], "the driver's rank-error line leads with the cap")
            # another failure, of a missing file or of a file below the cap, is raised as it is
            for line in (gone, other):
                self.assertEqual(line, "RuntimeError: Parent directory does not exist | cause=NoneType")
            # a write that fits, a cap of 0 (none) and the default cap: saved, nothing raised
            for mb, nbytes in (("1", 1000), ("0", 3 << 20), (None, 3 << 20)):
                self.assertEqual(lines(mb, nbytes)[0], "SAVED", f"cap {mb}")
                self.assertEqual(os.path.getsize(path), nbytes)
        note = mp._file_cap_note(os.path.join(tempfile.gettempdir(), "no_such_file_for_the_cap_note"))
        self.assertEqual(note, "")

    def test_log_tail_reads_only_the_end_and_flags_a_capped_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "rank0.log")
            with open(path, "w") as fh:
                fh.write("a" * (1 << 20) + "the end")
            with mock.patch.dict(os.environ, {mp.RANK_MAX_FILE_ENV: "1"}):
                tail = mp._log_tail(path, n=20)
            self.assertTrue(tail.startswith("[rank log reached"))
            self.assertTrue(tail.endswith("a" * 13 + "the end"))
            with mock.patch.dict(os.environ, {mp.RANK_MAX_FILE_ENV: "2"}):
                self.assertEqual(mp._log_tail(path, n=7), "the end")
            self.assertEqual(mp._log_tail(os.path.join(tmp, "missing.log")), "")

    def test_log_tail_surfaces_the_rank_error_hidden_by_exit_destructors(self):
        """A rank's real error followed by aiter's ``__del__`` noise at exit: the tail alone shows only the
        ``Exception ignored`` tracebacks, so the real exception line is put first."""
        ignored = ("Exception ignored while calling deallocator <function IPCBuffer.__del__ at 0x7f>:\n"
                   "Traceback (most recent call last):\n"
                   '  File "custom_all_reduce.py", line 745, in __del__\n'
                   "AttributeError: '_OpNamespace' 'aiter' object has no attribute 'free_meta_buffer'\n")
        handled = ("Module mooncake.ep was found but failed to import\nTraceback (most recent call last):\n"
                   "ImportError: Mooncake EP was not built.\n")
        real = ("[rank0]: Traceback (most recent call last):\n"
                '[rank0]:   File "cases_vllm.py", line 164, in check_build_prefix\n'
                "[rank0]:     raise ValueError(f\"LAYER_PREFIX_UNRESOLVED: ...\")\n"
                "[rank0]: ValueError: LAYER_PREFIX_UNRESOLVED: the served model constructs layer 4 as 'x.layers.4'\n")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "rank0.log")
            with open(path, "w") as fh:
                fh.write(handled + real + ignored * 6)
            tail = mp._log_tail(path, n=300)
            self.assertEqual(tail.splitlines()[0], "[rank error above the tail] ValueError: LAYER_PREFIX_UNRESOLVED: "
                                                   "the served model constructs layer 4 as 'x.layers.4'")
            self.assertTrue(tail.endswith(ignored[-100:]))     # followed by the tail itself
            with open(path, "w") as fh:
                fh.write(handled + real)           # already in the tail: not repeated
            self.assertEqual(mp._log_tail(path, n=1500), handled + real)
            with open(path, "w") as fh:
                fh.write("x" * 500 + ignored)      # only destructor noise: nothing to surface
            self.assertNotIn("[rank error", mp._log_tail(path, n=100))

    def _pool_task(self, tmp, fail_msg):
        task = Path(tmp)
        (task / "meta.json").write_text(json.dumps({"tp": 2}))
        (task / "mp_harness.py").write_text(textwrap.dedent('''
            import json, os, sys, time
            a = sys.argv
            ctl, rank = a[a.index("--ctl") + 1], int(os.environ["RANK"])
            first = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spawned")
            with open(first, "a") as fh:
                fh.write(os.environ["MASTER_PORT"] + "\\n")
            if rank == 0 and len(open(first).read().split()) <= 2:
                print(%r, flush=True); sys.exit(1)
            if rank == 0 or len(open(first).read().split()) > 2:
                json.dump({"rank": rank, "task": os.environ["MK_TASK_DIR"]},
                          open(os.path.join(ctl, f"rank{rank}.ready.json"), "w"))
            sys.stdin.read()
            ''' % fail_msg))
        return str(task)

    def test_pool_respawns_once_when_the_rendezvous_port_is_taken(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = self._pool_task(tmp, "DistNetworkError: The server socket has failed to listen on any local network address")
            pool = mp.RankPool(task, "/ovl", label="p", timeout=30, devices=["0", "1"])
            try:
                ready = pool.wait_ready()
                self.assertEqual([r["rank"] for r in ready], [0, 1])
                self.assertEqual({r["task"] for r in pool.ready}, {os.path.abspath(task)})
                self.assertEqual(pool.profile.get("respawned"), "rendezvous port taken")
            finally:
                pool.close(kill=True)
            ports = {int(p) for p in (Path(task) / "spawned").read_text().split()}
            self.assertEqual(len(ports), 2, "a fresh port for the respawn")
            self.assertTrue(all(p < mp._port_floor() for p in ports))

    def test_pool_other_setup_failures_are_not_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = self._pool_task(tmp, "cases.setup: CUDA out of memory")
            pool = mp.RankPool(task, "/ovl", label="p", timeout=30, devices=["0", "1"])
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                pool.wait_ready()
            self.assertLessEqual(len((Path(task) / "spawned").read_text().split()), 2, "spawned once")

    def test_pool_setup_timeout_names_the_ranks_that_were_ready_and_the_one_that_was_not(self):
        # Qwen3.8 QSA freeze preflight: ranks 1-3 were ready in two minutes, rank 0 never (a host driver fault on
        # its weight copies); "setup exceeded 1800s" alone did not say so.
        with tempfile.TemporaryDirectory() as tmp:
            task = Path(tmp)
            (task / "meta.json").write_text(json.dumps({"tp": 3}))
            (task / "mp_harness.py").write_text(textwrap.dedent('''
                import json, os, sys, time
                a = sys.argv
                ctl, rank = a[a.index("--ctl") + 1], int(os.environ["RANK"])
                print(f"rank {rank}: loading weights, exceeded 99s", flush=True)
                if rank != 0:
                    json.dump({"rank": rank}, open(os.path.join(ctl, f"rank{rank}.ready.json"), "w"))
                sys.stdin.read()
                '''))
            pool = mp.RankPool(str(task), "/ovl", label="synth_ref", timeout=3, devices=["0", "1", "2"])
            with self.assertRaises(TimeoutError) as cm:
                pool.wait_ready()
            m = str(cm.exception)
            self.assertRegex(m, r"^pool synth_ref: setup exceeded 3s; done: rank 1 after \d+ s, rank 2 after \d+ s; "
                                r"not done: rank 0 \(log \d+ bytes, last written \d+ s ago\)$")
            self.assertFalse(os.path.exists(pool.dir), "the pool is closed as before")
            self.assertTrue(all(p.poll() is not None for p in pool.procs), "every rank is killed as before")
            # what reads this text is not misled: one line, the limit is still the pool's
            import importlib.util
            scripts_dir = Path(mp.__file__).resolve().parent

            def load(name, path):       # by path: scripts/freeze_docker.py shadows the freeze_docker package
                spec = importlib.util.spec_from_file_location(name, path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod

            SR = load("_t_synth_ref", scripts_dir / "synth_ref.py")
            S = load("_t_fd_signatures", scripts_dir.parent / "freeze_docker" / "signatures.py")
            line = SR.timeout_message(3.2, 3, "explicit --timeout", m)
            self.assertNotIn("\n", line)
            self.assertIn("not done: rank 0 (log ", line)
            self.assertEqual(S.synth_ref_limit(line), (3.0, 3.0))
            self.assertEqual(S.synth_ref_limit("TimeoutError: " + m), (3.0, None))

    def test_pool_command_timeout_names_the_ranks_without_a_spawn_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = Path(tmp)
            (task / "meta.json").write_text(json.dumps({"tp": 2}))
            (task / "mp_harness.py").write_text(textwrap.dedent('''
                import json, os, sys
                a = sys.argv
                ctl, rank = a[a.index("--ctl") + 1], int(os.environ["RANK"])
                json.dump({"rank": rank}, open(os.path.join(ctl, f"rank{rank}.ready.json"), "w"))
                for line in sys.stdin:
                    cmd = json.loads(line)
                    if rank == 0:
                        json.dump({"rank": rank}, open(os.path.join(ctl, f"rank{rank}.{cmd['seq']}.json"), "w"))
                '''))
            pool = mp.RankPool(str(task), "/ovl", label="p", timeout=3, devices=["0", "1"])
            with self.assertRaises(TimeoutError) as cm:
                pool.run("oracle")
            self.assertRegex(str(cm.exception), r"^pool p: oracle exceeded 3s; done: rank 0; "
                                                r"not done: rank 1 \(log \d+ bytes, last written \d+ s ago\)$")

    def test_is_oom(self):
        self.assertTrue(mp.is_oom(RuntimeError("pool p: setup; rank 0 exited 1:\ntorch.OutOfMemoryError: HIP out of memory.")))
        self.assertTrue(mp.is_oom(RuntimeError("hipErrorOutOfMemory")))
        self.assertFalse(mp.is_oom(RuntimeError("pool p: setup; rank 0 exited 1: KeyError 'w'")))

    def test_too_few_devices_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            task = self._task(tmp, "pass\n")
            with self.assertRaisesRegex(RuntimeError, "needs 3 GPUs"):
                mp.run_leg(task, "/ovl", "list", devices=["0"], timeout=5)

    def test_only_a_main_thread_spawn_asks_ranks_to_die_with_it(self):
        with mock.patch.dict(os.environ, {"MK_PARENT_PID": "1"}):
            _, env = mp._leg_env({"tp": 1}, "/ovl", devices=["0"])
            self.assertEqual(env["MK_PARENT_PID"], str(os.getpid()))
            box = {}
            t = threading.Thread(target=lambda: box.update(env=mp._leg_env({"tp": 1}, "/ovl", devices=["0"])[1]))
            t.start()
            t.join()
            self.assertNotIn("MK_PARENT_PID", box["env"])

    @unittest.skipUnless(sys.platform.startswith("linux"), "prctl")
    def test_rank_dies_when_its_driver_is_killed(self):
        scripts = str(Path(mp.__file__).resolve().parent)
        rank = (f"import sys, time; sys.path.insert(0, {scripts!r}); import mp_harness as mp; "
                "mp._die_with_parent(); print('armed', flush=True); time.sleep(120)")
        driver = textwrap.dedent(f'''
            import os, subprocess, sys
            p = subprocess.Popen([sys.executable, "-c", {rank!r}], stdout=subprocess.PIPE, text=True,
                                 env=dict(os.environ, MK_PARENT_PID=str(os.getpid())), start_new_session=True)
            assert p.stdout.readline().strip() == "armed"
            print(p.pid, flush=True)
            import time; time.sleep(120)
            ''')
        d = subprocess.Popen([sys.executable, "-c", driver], stdout=subprocess.PIPE, text=True)
        child = int(d.stdout.readline())
        d.kill()
        d.wait()

        def alive(pid):
            try:
                with open(f"/proc/{pid}/stat") as fh:
                    return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
            except OSError:
                return False
        deadline = time.monotonic() + 10
        while alive(child) and time.monotonic() < deadline:
            time.sleep(0.05)
        dead = not alive(child)
        if not dead:
            os.kill(child, 9)
        self.assertTrue(dead, "rank outlived its killed driver")


if __name__ == "__main__":
    unittest.main()
