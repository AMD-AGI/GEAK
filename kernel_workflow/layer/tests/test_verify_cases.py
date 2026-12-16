"""CPU tests of the target_verify (speculative-decode verify) layer UT: the manifest cases and their acceptance
schedule, freeze_layer init / render_cases / meta, the prefix vehicle's step plan, the recorder's state window, the
replay's compact plan / slots / step matching, and that every decode path is unchanged."""

import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
import unittest.mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import cases_vllm as CV  # noqa: E402
import freeze_layer as FL  # noqa: E402
import prefix_live as PL  # noqa: E402
import ut_manifest as UM  # noqa: E402

try:
    import torch
    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False

SPEC_FLAG = ["--speculative-config", '{"method":"mtp","num_speculative_tokens":3}']


def _task(d, verify=None, widths=(1,), contexts=(1024, 20480), steps=7):
    meta = {"tp": 4, "context_buckets": list(contexts)}
    spec = {"steps": steps + 1, "widths": list(widths)}
    if verify:
        k, reqs = verify
        q = k + 1
        meta["verify"] = {"k": k, "q": q, "reqs": list(reqs), "decode_widths": list(widths)}
        meta["widths"] = sorted(set(widths) | {r * q for r in reqs})
        spec.update(spec_k=k, verify_reqs=list(reqs))
    else:
        meta["widths"] = list(widths)
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    json.dump(spec, open(os.path.join(d, "freeze_spec.json"), "w"))
    return d


class ManifestVerifyTest(unittest.TestCase):
    def test_verify_only_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            t = _task(d, verify=(3, (1, 2, 4)), widths=())
            m = UM.generate_prefix(t)
            sigs = [c["sig"] for c in m["layer_cases"]]
            self.assertEqual(sigs, ["w4_ctx1024_q4", "w4_ctx20480_q4", "w8_ctx1024_q4", "w8_ctx20480_q4",
                                    "w16_ctx1024_q4", "w16_ctx20480_q4"])
            self.assertEqual(m["dims"], ["regime", "width", "ctx", "q"])
            for c in m["layer_cases"]:
                self.assertEqual(c["regime"], "target_verify")
                self.assertEqual(c["width"], c["reqs"] * c["q"])
                sched = c["accept"]["schedule"]
                self.assertEqual((len(sched), len(sched[0])), (7, c["reqs"]))
                for r in range(c["reqs"]):
                    col = [sched[t][r] for t in range(6)]      # both extremes before the last step
                    self.assertIn(0, col)
                    self.assertIn(3, col)
            self.assertEqual(UM.problems(m, json.load(open(os.path.join(t, "meta.json")))), [])
            # the sequence / fresh / kv_write checks run from the most requests (every row r > 0 checked)
            self.assertEqual(m["sequence"]["from"], "w16_ctx1024_q4")
            # deterministic
            self.assertEqual(UM.sha(m), UM.sha(UM.generate_prefix(t)))

    def test_mixed_manifest_keeps_the_decode_cases(self):
        with tempfile.TemporaryDirectory() as d:
            dec = UM.generate_prefix(_task(d))
        with tempfile.TemporaryDirectory() as d:
            m = UM.generate_prefix(_task(d, verify=(1, (2,))))
            self.assertEqual(m["layer_cases"][:2], dec["layer_cases"])
            self.assertEqual([c["sig"] for c in m["layer_cases"][2:]], ["w4_ctx1024_q2", "w4_ctx20480_q2"])
            self.assertEqual(len({s for c in m["layer_cases"] for s in c["seeds"]}), 4)

    def test_decode_manifest_is_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            m = UM.generate_prefix(_task(d))
            self.assertEqual(m["dims"], ["regime", "width", "ctx"])
            self.assertTrue(all("accept" not in c and "q" not in c for c in m["layer_cases"]))

    def test_verify_problems(self):
        with tempfile.TemporaryDirectory() as d:
            m = UM.generate_prefix(_task(d, verify=(3, (2,)), widths=()))
            c = m["layer_cases"][0]
            self.assertEqual(UM.verify_problems(c), [])
            self.assertTrue(UM.verify_problems(dict(c, width=7)))
            bad = json.loads(json.dumps(c))
            bad["accept"]["schedule"][0][0] = 4
            self.assertTrue(any("outside" in p for p in UM.verify_problems(bad)))
            self.assertTrue(UM.verify_problems(dict(c, sig="w8_ctx1024")))

    def test_schedule_is_stable(self):
        self.assertEqual(UM.verify_schedule(500, 2, 3, 7), UM.verify_schedule(500, 2, 3, 7))
        self.assertNotEqual(UM.verify_schedule(500, 2, 3, 7), UM.verify_schedule(501, 2, 3, 7))

    def test_require_decode_verify(self):
        self.assertEqual(UM.require_decode("target_verify", "x", verify=True), "target_verify")
        with self.assertRaisesRegex(RuntimeError, "--spec-k"):
            UM.require_decode("target_verify", "x")
        for bad in ("draft", "prefill_chunk"):
            with self.assertRaises(RuntimeError):
                UM.require_decode(bad, "x", verify=True)
        with tempfile.TemporaryDirectory() as d:
            t = _task(d, verify=(3, (1,)), widths=())
            json.dump(UM.generate_prefix(t), open(UM.manifest_path(t), "w"))
            UM.require_decode_task(t, "here")
            with self.assertRaisesRegex(RuntimeError, "target_verify"):    # stage_gate: decode rows only
                UM.require_decode_task(t, "here", allow_verify=False)
            json.dump({"steps": 8}, open(os.path.join(t, "freeze_spec.json"), "w"))
            os.remove(os.path.join(t, "meta.json"))
            with self.assertRaisesRegex(RuntimeError, "target_verify"):
                UM.require_decode_task(t, "here")


class StepPlanTest(unittest.TestCase):
    """prefix_live's verify step plan (positions, accepted) follows the schedule."""

    def test_start_and_accepted(self):
        case = {"ctx": 100, "reqs": 2, "accept": {"schedule": [[0, 3], [3, 0], [1, 2]]}}
        self.assertEqual([PL.verify_start(case, t) for t in range(3)], [[100, 100], [101, 104], [105, 105]])
        self.assertEqual([PL.verify_accepted(case, t) for t in range(3)], [[1, 1], [1, 4], [4, 1]])
        self.assertEqual(PL.VERIFY_REGIME, UM.VERIFY)

    @unittest.skipUnless(HAVE_TORCH, "torch")
    def test_draft_tokens_seeded(self):
        a, b = PL.draft_tokens(7, 3, 2, 4, vocab=5000), PL.draft_tokens(7, 3, 2, 4, vocab=5000)
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(tuple(a.shape), (3, 2, 4))
        self.assertTrue(bool(((a >= PL.TOKEN_LO) & (a < 5000)).all()))

    def test_spec_tokens(self):
        self.assertEqual(PL.spec_tokens(types.SimpleNamespace(speculative_config=None)), 0)
        self.assertEqual(PL.spec_tokens(types.SimpleNamespace(
            speculative_config=types.SimpleNamespace(num_speculative_tokens=3))), 3)


class InitTest(unittest.TestCase):
    def setUp(self):
        env = unittest.mock.patch.dict(os.environ, {"MK_FW_DETECT": "off"})
        env.start()
        self.addCleanup(env.stop)
        self.tmp = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.tmp, "model"))

    def _init(self, *extra, flags=("--tensor-parallel-size", "4")):
        task = os.path.join(self.tmp, "t")
        argv = ["init", "--task", task, "--ut-mode", "lite", "--kind", "k", "--target", "m:C", "--index", "4",
                "--layer-indices", "4", "--model", os.path.join(self.tmp, "model"), "--tp", "4", "--tp-groups",
                "4+5+6+7", "--gpu-pool", "4", "--contexts", "1024", "--gpu-lock", "/x", "--framework", "vllm"]
        with contextlib.redirect_stdout(io.StringIO()):
            rc = FL.main(argv + list(extra) + ["--"] + list(flags))
        self.assertEqual(rc, 0)
        return json.load(open(os.path.join(task, "freeze_spec.json")))

    def test_decode_spec_unchanged(self):
        spec = self._init()
        self.assertEqual(spec["widths"], [1])
        self.assertNotIn("spec_k", spec)
        self.assertNotIn("verify", FL.render_cases(dict(spec, prefix="p")))

    def test_verify_spec(self):
        spec = self._init("--spec-k", "3", "--verify-reqs", "1,2,4", flags=tuple(SPEC_FLAG))
        self.assertEqual((spec["spec_k"], spec["verify_reqs"], spec["widths"]), (3, [1, 2, 4], []))
        self.assertEqual(FL.verify_meta(spec), {"k": 3, "q": 4, "reqs": [1, 2, 4], "decode_widths": [],
                                                "widths": [4, 8, 16]})
        txt = FL.render_cases(dict(spec, prefix="p"))
        self.assertIn('"verify": {"k": 3, "reqs": [1, 2, 4]}', txt)
        spec = self._init("--spec-k", "3", "--verify-reqs", "2", "--widths", "", flags=tuple(SPEC_FLAG))
        self.assertEqual(FL.verify_meta(spec)["widths"], [8])
        with self.assertRaisesRegex(ValueError, "spec row"):     # a hand-made spec with decode widths
            FL.verify_meta(dict(spec, widths=[1]))

    def test_verify_spec_refusals(self):
        for extra, flags, msg in ((("--spec-k", "3", "--verify-reqs", "1"), ("--tensor-parallel-size", "4"),
                                   "num_speculative_tokens None"),
                                  (("--spec-k", "2", "--verify-reqs", "1"), tuple(SPEC_FLAG), "gives num_spec"),
                                  (("--verify-reqs", "1"), tuple(SPEC_FLAG), None),
                                  (("--spec-k", "3"), tuple(SPEC_FLAG), None),
                                  # a decode row of a spec deployment is a spec row (0 drafts): never plain decode
                                  (("--spec-k", "3", "--verify-reqs", "1", "--widths", "1"), tuple(SPEC_FLAG), None),
                                  ((), tuple(SPEC_FLAG), "no --spec-k"),
                                  (("--widths", "1,2"), tuple(SPEC_FLAG), "no --spec-k")):
            with self.subTest(extra=extra):
                with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(io.StringIO()):
                    self._init(*extra, flags=flags)
                if msg:
                    self.assertIn(msg, str(cm.exception))

    def test_serve_spec_k(self):
        self.assertEqual(FL.serve_spec_k(SPEC_FLAG), 3)
        self.assertEqual(FL.serve_spec_k(["--speculative-config=" + SPEC_FLAG[1]]), 3)
        self.assertIsNone(FL.serve_spec_k(["--max-model-len", "10"]))
        with self.assertRaises(ValueError):
            FL.serve_spec_k(["--speculative-config", "{bad"])
        with self.assertRaises(ValueError):
            FL.serve_spec_k(["--speculative-config", '{"method":"mtp"}'])


def _step(seq_lens, q=1, acc=None, pages=1):
    ex = {"layer_name": "c", "block_size": 1000, "seq_lens": list(seq_lens),
          "kv_window": [{"seq_len": L, "first_block": 0, "block_ids": list(range(pages)), "pages": None}
                        for L in seq_lens]}
    if q > 1:
        ex["spec_decode"] = {"q": q, "num_accepted_tokens": list(acc or [1] * len(seq_lens)),
                             "num_decode_draft_tokens": [q - 1] * len(seq_lens)}
    return {"extra": ex}


class ReplayPlanTest(unittest.TestCase):
    def test_steps_near_separates_decode_and_verify(self):
        ref = {"steps": [_step([1025]), _step([1028], q=4), _step([1040], q=4, acc=[4]), _step([1028, 1028], q=4)]}
        self.assertEqual(CV.steps_near(ref, 1024), [0])
        self.assertEqual(CV.steps_near(ref, 1024, width=1, q=4), [1, 2])
        self.assertEqual(CV.steps_near(ref, 1024, width=2, q=4), [3])
        self.assertEqual(CV.steps_near(ref, 20480, width=1, q=4), [])
        self.assertEqual(CV.step_q(ref["steps"][1]["extra"]), 4)
        self.assertEqual(CV.step_q(ref["steps"][0]["extra"]), 1)

    @unittest.skipUnless(HAVE_TORCH, "torch")
    def test_step_num_tokens(self):
        self.assertEqual(CV.step_num_tokens(_step([1028, 1028], q=4), torch), 8)
        self.assertEqual(CV.step_num_tokens(_step([1028, 1028]), torch), 2)

    def test_plan_run_span_and_slots(self):
        wins = [[{"seq_len": 1028, "first_block": 0}, {"seq_len": 1028, "first_block": 0}]]
        self.assertEqual(CV.plan_run(wins, 139264), (4, 3, [(0, 0, 1), (0, 0, 2)], 1))
        # a verify state row: q columns + one unused block after it (rows not one contiguous run)
        self.assertEqual(CV.plan_run(wins, 139264, span=4), (12, 11, [(0, 3, 1), (0, 3, 6)], 4))
        rows = [(0, 3, 1), (0, 3, 5)]
        self.assertEqual(CV.token_slots(rows, [6, 6], 16, q=1), [16 + 5, 5 * 16 + 5])
        self.assertEqual(CV.token_slots(rows, [6, 6], 16, q=3), [16 + 3, 16 + 4, 16 + 5, 80 + 3, 80 + 4, 80 + 5])
        self.assertEqual(CV.token_slots(rows, [6], 16, uses_slot_mapping=False, q=3), [CV.PAD_SLOT_ID] * 3)

    def test_follows_caches_verify(self):
        mk = lambda L, acc=None, q=4: {"c": dict(_step([L], q=q, acc=acc)["extra"])}  # noqa: E731
        self.assertTrue(CV.follows_caches(mk(1028), mk(1031, acc=[3])))
        self.assertFalse(CV.follows_caches(mk(1028), mk(1032, acc=[3])))
        self.assertFalse(CV.follows_caches(mk(1028), {"c": dict(_step([1029])["extra"])}))
        self.assertTrue(CV.follows_caches({"c": dict(_step([1028])["extra"])}, {"c": dict(_step([1029])["extra"])}))
        self.assertEqual(CV.spec_of_records(mk(1031, acc=[3])), (4, [3]))
        self.assertEqual(CV.spec_of_records({"c": dict(_step([1029])["extra"])}), (1, None))

    def test_sig_q(self):
        dc = CV.DecoderCases("/x", target="m:C", prefix="p", contexts=[1024], widths=[], verify={"k": 3, "reqs": [1]})
        self.assertEqual((dc._sig_q("w4_ctx1024_q4"), dc._sig_q("w4_ctx1024")), (4, 1))
        dc = CV.DecoderCases("/x", target="m:C", prefix="p", contexts=[1024], widths=[1])
        self.assertIsNone(dc.verify)
        self.assertEqual(dc._sig_q("w1_ctx1024"), 1)


@unittest.skipUnless(HAVE_TORCH, "torch")
class RecorderTest(unittest.TestCase):
    def test_state_window(self):
        import layer_capture as LC
        bt = torch.tensor([5, 6, 7, 8], dtype=torch.int32)
        b0, ids = LC._state_window(bt, 1028, 139264, 139265, None, torch)
        self.assertEqual((b0, ids.tolist()), (0, [5]))
        b0, ids = LC._state_window(bt, 1028, 139264, 139265, {"q": 4}, torch)
        self.assertEqual((b0, ids.tolist()), (0, [5, 6, 7, 8]))

    def test_spec_record(self):
        import layer_capture as LC
        self.assertIsNone(LC.spec_record(types.SimpleNamespace()))
        md = types.SimpleNamespace(_mk_spec={"q": 4, "num_accepted_tokens": torch.tensor([2, 1]),
                                             "num_decode_draft_tokens": torch.tensor([3, 3])})
        r = LC.spec_record(md)
        self.assertEqual((r["q"], r["num_accepted_tokens"].tolist()), (4, [2, 1]))


@unittest.skipUnless(HAVE_TORCH, "torch")
class VerifyMetadataTest(unittest.TestCase):
    """fw_vllm.verify_group_metadata: the CommonAttentionMetadata a verify batch gets, the spec kwargs only for a
    builder vLLM's model state gives them to, no capture build; decode_group_metadata unchanged for q 1."""

    def test_metadata(self):
        import dataclasses
        import fw_vllm as FW

        @dataclasses.dataclass
        class CM:
            query_start_loc: object = None
            query_start_loc_cpu: object = None
            seq_lens: object = None
            seq_lens_cpu_upper_bound: object = None
            num_reqs: int = 0
            num_actual_tokens: int = 0
            max_query_len: int = 0
            max_seq_len: int = 0
            block_table_tensor: object = None
            slot_mapping: object = None
            causal: bool = True
            positions: object = None
            is_prefilling: object = None
            req_idx: object = None
            _token_to_req_indices_cache: object = None

        calls = []

        class Group:
            def __init__(self, mamba):
                self.mamba = mamba

            def build_metadata(self, cm, **kw):
                calls.append((cm, kw))
                return types.SimpleNamespace()

            def build_metadata_for_cudagraph_capture(self, cm):
                calls.append((cm, "capture"))
                return types.SimpleNamespace()

        def kwargs(group, n, acc, drafts, is_pref):
            return {"num_accepted_tokens": acc, "num_decode_draft_tokens_cpu": drafts} if group.mamba else {}

        mod = types.ModuleType("vllm.v1.attention.backend")
        mod.CommonAttentionMetadata = CM
        caches = [types.SimpleNamespace(name="s", group=Group(True)), types.SimpleNamespace(name="a", group=Group(False))]
        sl = torch.tensor([1028, 1031], dtype=torch.int32)
        kv = CV.MultiKV({}, {"s": "BT", "a": "BT2"}, {"s": "S", "a": "S2"}, sl, torch.arange(8), q=4,
                        accepted=torch.tensor([1, 3], dtype=torch.int32))
        self.assertEqual(kv.num_tokens, 8)
        with unittest.mock.patch.dict(sys.modules, {"vllm.v1.attention.backend": mod}), \
                unittest.mock.patch.object(FW, "spec_builder_kwargs", kwargs), \
                unittest.mock.patch.object(FW, "common_metadata", lambda cls, kw: cls(**kw)):
            md = FW.decode_group_metadata(caches, kv, "cpu")
            # the graph build is the server's capture build (accepted placeholder), refreshed before a replay
            calls_eager = list(calls)
            del calls[:]
            FW.decode_group_metadata(caches, kv, "cpu", graph=True)
            self.assertEqual([k for _, k in calls], ["capture", "capture"])
            self.assertEqual(calls[0][0].max_query_len, 4)
        (cm, kw), (cm2, kw2) = calls_eager
        self.assertEqual(cm.query_start_loc_cpu.tolist(), [0, 4, 8])
        self.assertEqual((cm.num_reqs, cm.num_actual_tokens, cm.max_query_len), (2, 8, 4))
        self.assertFalse(bool(cm.is_prefilling.any()))
        self.assertEqual(kw["num_accepted_tokens"].tolist(), [1, 3])
        self.assertEqual(kw["num_decode_draft_tokens_cpu"].tolist(), [3, 3])
        self.assertEqual(kw2, {})
        self.assertEqual(md["s"]._mk_spec["q"], 4)
        self.assertFalse(hasattr(md["a"], "_mk_spec"))


class VerifyRunChoiceTest(unittest.TestCase):
    """Which verify steps the sequence / fresh / kv_write / graph-replay checks take."""

    def test_fresh_accepted_differs_per_request(self):
        self.assertEqual(CV.fresh_accepted(1, 1, 4), [1])
        self.assertEqual([CV.fresh_accepted(t, 4, 4) for t in (1, 2)], [[1, 2, 3, 4], [2, 3, 4, 1]])
        cols = {a - 1 for t in range(1, 5) for a in CV.fresh_accepted(t, 2, 4)}
        self.assertEqual(cols, {0, 1, 2, 3})

    def test_run_sigs_most_requests_first(self):
        dc = CV.DecoderCases("/x", target="m:C", prefix="p", contexts=[1024, 20480], widths=[],
                             verify={"k": 3, "reqs": [1, 2, 4]})
        sigs = [("w4_ctx1024_q4", 4, 1024, [0]), ("w4_ctx20480_q4", 4, 20480, [1]),
                ("w16_ctx1024_q4", 16, 1024, [2]), ("w16_ctx20480_q4", 16, 20480, [3])]
        with unittest.mock.patch.object(CV.DecoderCases, "sigs", lambda self: sigs):
            self.assertEqual([x[0] for x in dc._run_sigs()],
                             ["w16_ctx1024_q4", "w16_ctx20480_q4", "w4_ctx1024_q4", "w4_ctx20480_q4"])
        dec = CV.DecoderCases("/x", target="m:C", prefix="p", contexts=[1024], widths=[1, 8])
        dsigs = [("w1_ctx1024", 1, 1024, [0]), ("w8_ctx1024", 8, 1024, [1])]
        with unittest.mock.patch.object(CV.DecoderCases, "sigs", lambda self: dsigs):
            self.assertEqual(dec._run_sigs(), dsigs)    # decode: unchanged order

    def test_replay_step_and_vectors(self):
        accs = [[1, 1, 1, 1], [4, 1, 4, 4], [1, 4, 2, 4], [3, 4, 2, 1], [1, 4, 1, 4]]
        j = CV.pick_replay_step(accs)
        self.assertEqual(j, 3)                 # most distinct values, never the all-1 first step
        vecs = CV.replay_accepted(accs, accs[j])
        self.assertEqual(vecs[0], accs[3])
        self.assertEqual(len(vecs), 5)
        self.assertTrue(all(v != vecs[0] for v in vecs[1:]))
        self.assertEqual(CV.replay_accepted([[2, 2], [2, 2]], [2, 2]), [[2, 2]])


@unittest.skipUnless(HAVE_TORCH, "torch")
class CopyMetadataTest(unittest.TestCase):
    """fw_vllm.copy_metadata: a captured metadata rewritten in place with the next replay's values (the server's
    persistent FULL-graph buffers)."""

    def test_copy_in_place(self):
        import dataclasses
        import fw_vllm as FW

        @dataclasses.dataclass
        class M:
            n: int
            acc: object
            idx: object
            nested: object = None
            _mk_spec: object = None

        cap = M(2, torch.tensor([4, 4], dtype=torch.int32), torch.tensor([[1, 2], [6, 7]]), {"x": torch.zeros(2)})
        acc_ptr = cap.acc.data_ptr()
        real = M(2, torch.tensor([1, 3], dtype=torch.int32), torch.tensor([[1, 2], [6, 7]]), {"x": torch.ones(2)},
                 _mk_spec={"q": 4})
        FW.copy_metadata({"s": cap}, {"s": real})
        self.assertEqual(cap.acc.tolist(), [1, 3])
        self.assertEqual(cap.acc.data_ptr(), acc_ptr)       # in place: the graph's pointer keeps reading it
        self.assertEqual(cap.nested["x"].tolist(), [1.0, 1.0])
        self.assertIsNone(cap._mk_spec)
        with self.assertRaisesRegex(ValueError, "captured 2 != 3"):
            FW.copy_metadata(cap, M(3, real.acc, real.idx, real.nested))
        with self.assertRaisesRegex(ValueError, "cannot take"):
            FW.copy_metadata(cap, M(2, torch.tensor([1, 3, 4], dtype=torch.int32), real.idx, real.nested))


@unittest.skipUnless(HAVE_TORCH, "torch")
class VerifyFreezeSlotTest(unittest.TestCase):
    """verify_freeze's static slot-unit check covers a verify step's q slots per sequence (it skipped them)."""

    def test_verify_slots(self):
        import verify_freeze as VF
        state = {"key": "s", "spec_decode": {"q": 4}, "kv_window": [{"seq_len": 1028, "block_ids": [5, 6, 7, 8]}]}

        def attn(slots, ids=((64, 65), (90,))):
            return {"key": "a", "entries_per_block": 16, "slot_mapping": torch.tensor(slots),
                    "kv_window": [{"seq_len": 1028, "block_ids": torch.tensor(list(b))} for b in ids]}
        ok = attn([64 * 16 + 14, 64 * 16 + 15, 65 * 16, 65 * 16 + 1] + [90 * 16 + x for x in range(4)])
        self.assertEqual(VF._kv_entry_problems([state, ok], True), [])
        # sequence 1's tokens in sequence 0's block: caught now (a decode-only check skipped every verify step)
        bad = attn([64 * 16 + 14, 64 * 16 + 15, 65 * 16, 65 * 16 + 1] + [64 * 16 + x for x in range(4)])
        p = VF._kv_entry_problems([state, bad], True)
        self.assertEqual(len(p), 1)
        self.assertIn("verify sequence 1", p[0])
        # a decode step: unchanged rule
        dec = attn([64 * 16 + 3, 90 * 16 + 2])
        self.assertEqual(VF._kv_entry_problems([dec], False), [])
        self.assertTrue(VF._kv_entry_problems([attn([3, 90 * 16 + 2])], False))


class GuardHandbackTest(unittest.TestCase):
    def test_spec_decode_problems(self):
        sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "runtime"))
        from mk_runtime import guard as G
        mod = lambda *vals: types.SimpleNamespace(modules=lambda: [types.SimpleNamespace(num_spec=v) for v in vals])  # noqa: E731
        self.assertEqual(G.spec_decode_problems(mod(0), None), [])
        self.assertEqual(G.spec_decode_problems(mod(3, 3), {"num_speculative_tokens": 3}), [])
        self.assertTrue(G.spec_decode_problems(mod(1), {"num_speculative_tokens": 3}))
        self.assertTrue(G.spec_decode_problems(mod(), {"num_speculative_tokens": 3}))

    def test_guard_doc_records_spec_decode(self):
        import fuse_gate as FG
        with tempfile.TemporaryDirectory() as d:
            t = _task(d, verify=(3, (1, 2)), widths=())
            json.dump(UM.generate_prefix(t), open(UM.manifest_path(t), "w"))
            doc = FG.guard_doc(t)
            self.assertEqual(doc["spec_decode"]["num_speculative_tokens"], 3)
            self.assertEqual(doc["spec_decode"]["phases"], ["target_verify"])
        with tempfile.TemporaryDirectory() as d:
            self.assertNotIn("spec_decode", FG.guard_doc(_task(d)))

    def test_refusals(self):
        import handback as HB
        dec = HB.freeze_refusals(["decode"], [1], 1024, 4)
        self.assertEqual(dec, HB.freeze_refusals(["decode"], [1], 1024, 4, verify=None))
        ver = [r["what"] for r in HB.freeze_refusals(["target_verify"], [4], 1024, 4, verify={"k": 3})]
        self.assertIn("num_speculative_tokens != 3", ver)
        self.assertIn("prefill / extend", ver)
        self.assertTrue(any(w.startswith("decode (") for w in ver))

    def test_refusals_per_phase(self):
        """A decode width and a verify token count never stand in for each other (decode 1 + verify 1 request x 4
        tokens must not admit a decode batch of 4 sequences)."""
        import handback as HB
        dec = [r["what"] for r in HB.freeze_refusals(["decode"], [1, 4], 1024, 4, excluded_step_types=["draft"])]
        self.assertIn("width not in [1, 4]", dec)
        rs = HB.freeze_refusals(["decode", "target_verify"], [1, 4], 1024, 4, excluded_step_types=["draft"],
                                verify={"k": 3, "reqs": [1], "decode_widths": [1]})
        what = [r["what"] for r in rs]
        self.assertIn("decode width not in [1]", what)
        self.assertIn("target_verify requests not in [1] (tokens not in [4])", what)
        self.assertNotIn("width not in [1, 4]", what)
        draft = next(r for r in rs if r["what"] == "draft")
        self.assertNotIn("decode only", draft["reason"])
        self.assertIn("decode, target_verify", draft["reason"])
        only = [r["what"] for r in HB.freeze_refusals(["target_verify"], [4, 8], 1024, 4,
                                                      verify={"k": 3, "reqs": [1, 2], "decode_widths": []})]
        self.assertFalse(any(w.startswith("decode width") for w in only))
        self.assertIn("target_verify requests not in [1, 2] (tokens not in [4, 8])", only)


if __name__ == "__main__":
    unittest.main()
