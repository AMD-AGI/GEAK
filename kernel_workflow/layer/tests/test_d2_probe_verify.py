"""CPU tests of stage_probe on MTP target_verify batches (D2): the fresh (empty-cache) verify sequence on one layout
with num_accepted cycling, the call's spec (q, num_accepted) carried into the judged extra (not the source step's),
a verify state window's q columns in the block table."""

import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))
_RT = os.path.join(os.path.dirname(_HERE), "runtime")
if _RT not in sys.path:
    sys.path.insert(0, _RT)

import torch  # noqa: E402

import stage_probe as SP  # noqa: E402


class ProbeVerifyTest(unittest.TestCase):
    def test_window_extra_verify_columns(self):
        """A verify state window: q state columns of one block-size-long sequence (the capture's block table
        [R, q]); the probe's block table spans the columns (it crashed: expanded size 1 vs 4)."""
        kv = {"windows": [{"seq_len": 1028, "first_block": 0, "n": 4}], "slots": [140288, 140289, 140290, 140291],
              "block_size": 139264}
        pages = [torch.zeros(4, 1, 1, 8, dtype=torch.int8)]
        ex = SP._window_extra({"seq_lens": torch.tensor([1], dtype=torch.int32)}, kv, pages)
        self.assertEqual(ex["block_table"].tolist(), [[0, 1, 2, 3]])
        # decode: unchanged
        kv = {"windows": [{"seq_len": 300, "first_block": 1, "n": 2}], "slots": [299], "block_size": 128}
        ex = SP._window_extra({}, kv, [torch.zeros(2, 4)])
        self.assertEqual(ex["block_table"].tolist(), [[-1, 0, 1]])

    def test_extra_multi_takes_the_calls_accepted(self):
        rec = {"key": "attn", "block_size": 64, "spec_decode": {"q": 4, "num_accepted_tokens": torch.tensor([1, 1]),
                                                                "num_decode_draft_tokens": torch.tensor([3, 3])},
               "kv_window": [{"seq_len": 70, "first_block": 0, "pages": torch.zeros(4, 2)}] * 2}
        kv = {"multi": True, "caches": {"attn": {"windows": [{"seq_len": 70, "first_block": 0, "n": 4}] * 2,
                                                 "block_size": 64, "slots": [5, 6, 7, 8, 9, 10, 11, 12],
                                                 "pre": [torch.ones(4, 2), torch.ones(4, 2)]}},
              "seq_lens": [70, 70], "spec_decode": {"q": 4, "num_accepted_tokens": [3, 2]}}
        ex = SP._extra_multi(dict(rec), kv)
        self.assertEqual(ex["spec_decode"]["num_accepted_tokens"].tolist(), [3, 2])
        self.assertEqual(ex["spec_decode"]["num_decode_draft_tokens"].tolist(), [3, 3])     # kept
        self.assertEqual(rec["spec_decode"]["num_accepted_tokens"].tolist(), [1, 1])        # source untouched
        # the kv_caches format too
        ex = SP._extra_multi({"kv_caches": [dict(rec)], "seq_lens": torch.tensor([70, 70])}, kv)
        self.assertEqual(ex["kv_caches"][0]["spec_decode"]["num_accepted_tokens"].tolist(), [3, 2])
        # a decode call: nothing added
        kv.pop("spec_decode")
        rec2 = {k: v for k, v in rec.items() if k != "spec_decode"}
        self.assertNotIn("spec_decode", SP._extra_multi(dict(rec2), kv))

    def _fake(self, q=4, w=2, steps=3):
        import cases_vllm as CV
        calls = []

        class Slot:
            name, block_size, uses_slot_mapping, geom = "attn", 1024, True, {"state": True}

        class Env:
            device = "cpu"
            caches = [Slot()]

            def fresh_multi_kv(self, seq_lens, n_max, recs, q=1, accepted=None):
                calls.append(("fresh", list(seq_lens), n_max, q, list(accepted)))
                b = torch.zeros(10, 4)
                return types.SimpleNamespace(bufs={"attn": (b, b)})

            def _tables(self, c, rows, scratch, n_logical, seq_lens, q=1):
                calls.append(("tables", rows, scratch, n_logical, list(seq_lens), q))
                return torch.zeros(1), torch.tensor(CV.token_slots(rows, seq_lens, c.block_size, True, q=q))

            def _multi(self, bufs, tables, slots, seq_lens, q=1, accepted=None):
                return CV.MultiKV(bufs, tables, slots, torch.tensor(seq_lens), torch.zeros(1), q=q,
                                  accepted=torch.tensor(accepted, dtype=torch.int32))

        C = types.SimpleNamespace(env=Env(), random_args=lambda s, g, kv=None: (
            (torch.zeros(w * q, 8), torch.zeros(w * q, dtype=torch.int64)), {}, None))
        return CV, C, calls

    def test_build_multi_verify(self):
        q, w, steps = 4, 2, 3
        CV, C, calls = self._fake(q, w, steps)
        out = {"single": [], "cached": [], "fresh": []}
        r0 = {"attn": {"kv_window": [{"seq_len": 9}] * w}}
        SP._build_multi_verify(C, CV, C.env, {}, 0, r0, w, q, steps, torch.Generator(), out)
        self.assertEqual(len(out["fresh"]), steps)
        self.assertEqual(sum(1 for c in calls if c[0] == "fresh"), 1)     # ONE layout for the whole sequence
        for t, case in enumerate(out["fresh"], 1):
            kv = case["args"][2]
            self.assertEqual(kv.q, q)
            self.assertEqual(kv.accepted.tolist(), CV.fresh_accepted(t, w, q))
            self.assertEqual(kv.seq_lens.tolist(), [t - 1 + q] * w)
            self.assertIs(kv.bufs, out["fresh"][0]["args"][2].bufs)
            # positions: t - 1 .. t + q - 2 per request
            self.assertEqual(case["args"][0][1].tolist(), list(range(t - 1, t - 1 + q)) * w)
            self.assertEqual(case["mwin"]["attn"], [{"seq_len": t - 1 + q, "first_block": 0, "n": q}] * w)
        tabs = [c for c in calls if c[0] == "tables"]
        self.assertTrue(all(c[1] == tabs[0][1] for c in tabs))           # the same rows every step
        self.assertEqual(tabs[0][1], [(0, q - 1, 1), (0, q - 1, 1 + q + 1)])


class VerifyNumericsTest(unittest.TestCase):
    def test_compose_only_flagged_ports_on_verify_calls(self):
        num = {"tol": 4e-6, "verify_compose": "tokens", "derivation": ["one token"]}
        self.assertIs(SP.verify_numerics(num, 1), num)                      # decode: unchanged
        v = SP.verify_numerics(num, 4)
        self.assertAlmostEqual(v["tol"], 16e-6)
        self.assertEqual(v["verify_composed"], {"q": 4, "single_token": {"tol": 4e-6}})
        self.assertEqual(num["tol"], 4e-6)                                   # not mutated
        plain = {"tol": 0.0156}
        self.assertIs(SP.verify_numerics(plain, 4), plain)                  # unflagged: unchanged
        exact = {"tol": 0.0, "max_abs": 0.0, "verify_compose": "tokens"}
        self.assertEqual(SP.verify_numerics(exact, 4)["max_abs"], 0.0)       # exact stays exact

    def test_call_q(self):
        self.assertEqual(SP.call_q({"kv": {"multi": True, "spec_decode": {"q": 4, "num_accepted_tokens": [1]}}}), 4)
        self.assertEqual(SP.call_q({"kv": {"multi": True}}), 1)
        self.assertEqual(SP.call_q({}), 1)


if __name__ == "__main__":
    unittest.main()
