"""CPU tests of the redraw of router-blind random / replay draws.

With a width-1 decode case the branch has one token; when that token is a router near tie without an
alternative branch, ``layer_compare`` skips it and the draw sees nothing of the MoE / all-reduce half. The
native oracle leg redraws such a draw (``DecoderCases.informative``, ``mp_harness._draw_picker``) and the
refs / candidate legs draw the same seeds (``_baseline_random.seeds.rank<r>.json``).
"""

import argparse
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import torch  # noqa: E402

import cases_vllm as CV  # noqa: E402
import freeze_layer as FL  # noqa: E402
import mp_harness as mp  # noqa: E402

NAN = float("nan")


def _cases(tie_rel=0.0174, form="decoder_residual"):
    c = CV.DecoderCases("/nonexistent", target="m:C", prefix="model.layers.0", contexts=[1024], widths=[1])
    c.compare = {"form": form, "router": {"module": "gate", "topk": 4, "tie_rel": tie_rel}}
    return c


def _out(gap, alt_finite, rows=1, h=8):
    branch = torch.randn(rows, h)
    alt = torch.randn(rows, h) if alt_finite else torch.full((rows, h), NAN)
    return (branch, torch.randn(rows, h), torch.randn(rows, h), torch.tensor(gap), alt)


class InformativeTest(unittest.TestCase):
    def test_single_near_tie_without_alt_is_blind(self):
        self.assertFalse(_cases().informative(_out([1e-4], False)))

    def test_near_tie_with_alt_is_compared(self):
        self.assertTrue(_cases().informative(_out([1e-4], True)))

    def test_replay_has_no_alt(self):
        self.assertFalse(_cases().informative(_out([1e-4], True), with_alt=False))
        self.assertTrue(_cases().informative(_out([0.05], True), with_alt=False))

    def test_clear_gap(self):
        self.assertTrue(_cases().informative(_out([0.05], False)))

    def test_one_clear_row_of_several(self):
        self.assertTrue(_cases().informative(_out([1e-4, 0.05], False, rows=2)))
        self.assertFalse(_cases().informative(_out([1e-4, 2e-4], False, rows=2)))

    def test_no_router_or_no_tie_rel(self):
        self.assertTrue(_cases(tie_rel=0.0).informative(_out([1e-4], False)))
        c = _cases()
        c.compare = None
        self.assertTrue(c.informative(_out([1e-4], False)))

    def test_nan_gap_is_not_a_tie(self):
        self.assertTrue(_cases().informative(_out([NAN], False)))

    def test_carried_form(self):
        c = _cases(form="carried")
        c.compare.update(outputs=[{"rule": "abs"}, {"rule": "increment", "arg": 1}], branch=0)
        b = torch.randn(1, 8)
        blind = (b, torch.randn(1, 8), torch.randn(1, 8), torch.tensor([1e-4]), torch.full((1, 8), NAN))
        self.assertFalse(c.informative(blind))
        seen = (b, torch.randn(1, 8), torch.randn(1, 8), torch.tensor([0.05]), torch.full((1, 8), NAN))
        self.assertTrue(c.informative(seen))


class ReplaySeedTest(unittest.TestCase):
    def test_default_and_redrawn(self):
        c = _cases()
        self.assertEqual([c._replay_seed(j) for j in range(3)], [200, 201, 202])
        c.set_draw_seeds({"201": 1201})
        self.assertEqual([c._replay_seed(j) for j in range(3)], [200, 1201, 202])
        c.set_draw_seeds(None)
        self.assertEqual(c._replay_seed(1), 201)


class _Ctl:
    def __init__(self):
        self.calls = 0

    def agree(self, ok):
        self.calls += 1
        return bool(ok)


class _FakeCases:
    """Native output = the seed; ``informative`` false for the seeds in ``blind``."""

    def __init__(self, blind=()):
        self.blind = set(blind)

    def compare_call(self, args):
        return args

    call = compare_call

    def informative(self, out):
        return out not in self.blind


def _make(rng):
    return rng.initial_seed()


class DrawPickerTest(unittest.TestCase):
    def test_informative_first_draw_kept(self):
        pick = mp._draw_picker(_FakeCases(), _Ctl(), torch, "cpu")
        self.assertEqual(pick(_make, 1), (1, 1))

    def test_blind_draws_redrawn(self):
        s = mp.REDRAW_STRIDE
        pick = mp._draw_picker(_FakeCases(blind={1, 1 + s}), _Ctl(), torch, "cpu")
        self.assertEqual(pick(_make, 1), (1 + 2 * s, 1 + 2 * s))

    def test_gives_up_after_redraws(self):
        s = mp.REDRAW_STRIDE
        blind = {7 + k * s for k in range(mp.REDRAWS + 1)}
        pick = mp._draw_picker(_FakeCases(blind=blind), _Ctl(), torch, "cpu")
        self.assertEqual(pick(_make, 7, label="replay")[0], 7 + mp.REDRAWS * s)
        self.assertEqual(pick.blind, ["replay|7"])

    def test_found_draws_not_listed_blind(self):
        s = mp.REDRAW_STRIDE
        pick = mp._draw_picker(_FakeCases(blind={1, 1 + s}), _Ctl(), torch, "cpu")
        pick(_make, 1, label="w1")
        self.assertEqual(pick.blind, [])

    def test_replay_screening_ignores_alt(self):
        class Alt(_FakeCases):
            def informative(self, out, with_alt=True):
                return with_alt or out not in self.blind
        s = mp.REDRAW_STRIDE
        c = Alt(blind={4})
        self.assertEqual(mp._draw_picker(c, _Ctl(), torch, "cpu")(_make, 4)[0], 4)
        self.assertEqual(mp._draw_picker(c, _Ctl(), torch, "cpu")(_make, 4, with_alt=False)[0], 4 + s)

    def test_without_informative_no_agree(self):
        class C:
            def compare_call(self, args):
                return args

            call = compare_call
        ctl = _Ctl()
        pick = mp._draw_picker(C(), ctl, torch, "cpu")
        self.assertEqual(pick(_make, 3), (3, 3))
        self.assertEqual(ctl.calls, 0)

    def test_rank_disagreement_redraws(self):
        class Min(_Ctl):
            def agree(self, ok):
                self.calls += 1
                return False if self.calls == 1 else bool(ok)
        pick = mp._draw_picker(_FakeCases(), Min(), torch, "cpu")
        self.assertEqual(pick(_make, 2)[0], 2 + mp.REDRAW_STRIDE)


class CorrectLegSeedsTest(unittest.TestCase):
    """The refs / candidate legs draw what the oracle leg recorded."""

    def _run(self, seeds, seed=0):
        with tempfile.TemporaryDirectory() as d:
            blob = os.path.join(d, "_baseline_random")
            torch.save({}, f"{blob}.rank0.pt")
            if seeds is not None:
                with open(mp._seeds_path(blob, 0), "w") as fh:
                    json.dump(seeds, fh)
            got = {}

            class Cases:
                def set_draw_seeds(self, replay=None):
                    got["replay"] = replay

                def replay(self, h, meta):
                    return None

                def random_shapes(self, h, meta):
                    return [{"sig": "w1", "make_inputs": _make}]

                def compare_call(self, args):
                    return args

                call = compare_call

            def run_correctness(regime, **kw):
                got["draws"] = [kw["random_shapes"][0]["make_inputs"](torch.Generator().manual_seed(i))
                                for i in range(3)]
                return True, {}

            h = mock.Mock(run_correctness=run_correctness, HarnessIncompleteError=RuntimeError)
            book = mock.Mock(wrap=lambda name, fn, **kw: fn, mismatches=lambda: [])
            a = argparse.Namespace(seed=seed, draws=3, baseline_blob=blob)
            mp._correct_body(h, Cases(), {"tol": 0.02, "require_independence": False}, a, 0, torch, book)
            return got

    def test_redrawn_seeds_used(self):
        got = self._run({"random": {"w1|1": 1001}, "replay": {"200": 1200}})
        self.assertEqual(got["draws"], [0, 1001, 2])
        self.assertEqual(got["replay"], {"200": 1200})

    def test_no_seeds_file_unchanged(self):
        got = self._run(None)
        self.assertEqual(got["draws"], [0, 1, 2])
        self.assertIsNone(got["replay"])

    def test_seed_shift_composes(self):
        got = self._run({"random": {"w1|6": 1006}}, seed=5)
        self.assertEqual(got["draws"], [5, 1006, 7])


def _replay_cases(form="decoder_residual"):
    """DecoderCases with a fake one-step capture whose layer rewrites hidden / residual in place."""
    c = _cases(form=form)
    c.compare.update(hidden_arg=1, residual_arg=2)
    step = {"args": [torch.tensor([5]), torch.randn(1, 8), torch.randn(1, 8)], "kwargs": {}}
    c.sigs = lambda: [("w1_ctx1024", 1, 1024, [0])]
    c.args = lambda s, kv=None: (tuple(s["args"]), dict(s["kwargs"]), None)
    c.ref_out = lambda s: (torch.zeros(1, 8), torch.zeros(1, 8))

    def forward(kv, pos, hidden, residual):
        out = (hidden * 2, hidden + residual)
        hidden.zero_()
        residual.zero_()
        return out

    c.env = mock.Mock(device="cpu", forward=forward, ref={"steps": [step]})
    c.random_args = lambda s, g, kv=None: ((s["args"][0], torch.randn(1, 8, generator=g),
                                            torch.randn(1, 8, generator=g)), {}, kv)
    return c


class ReplayAltTest(unittest.TestCase):
    """The replay reads back the near-tie alternative branch, from an eager call on the case's own inputs."""

    def test_alt_from_the_case_inputs(self):
        c = _replay_cases()
        seen = []

        def alt_branch(args, branch, gaps):
            seen.append([t.clone() for t in args[0][1:]])
            return torch.full_like(branch, 3.0)
        c._alt_branch = alt_branch
        r = c.replay(None, {})
        for case in r["cases"]:
            r["fill"](case)
            r["run"]()
            got = r["read_out"]()
            self.assertEqual(len(got), 5)
            self.assertTrue(torch.equal(got[4], torch.full((1, 8), 3.0)))
            self.assertTrue(torch.equal(seen[-1][0], case["_vals"][0]))
            self.assertTrue(torch.equal(seen[-1][1], case["_vals"][1]))
            self.assertTrue(torch.equal(got[0], case["_vals"][0] * 2))
        self.assertEqual(len(seen), c.replay_draws)

    def test_spec_declares_alt(self):
        self.assertTrue(_replay_cases().replay_draws_spec(None, {})["with_alt"])
        self.assertFalse(_replay_cases(form="carried").replay_draws_spec(None, {})["with_alt"])


class BlindReportTest(unittest.TestCase):
    def test_verify_warns_on_blind_draws(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("verify_freeze", os.path.join(os.path.join(os.path.dirname(_HERE), "scripts"),
                                                                                     "verify_freeze.py"))
        VF = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(VF)
        rep = VF.Report()
        VF.eval_noise({"max_rel_err": 0.0, "cases": 3, "blind_draws": ["replay|200"]}, {"tol": 0.02}, rep, 0.1)
        self.assertTrue(any("replay|200" in w for w in rep.warnings))
        self.assertEqual(rep.errors, [])
        rep = VF.Report()
        VF.eval_noise({"max_rel_err": 0.0, "cases": 3}, {"tol": 0.02}, rep, 0.1)
        self.assertEqual(rep.warnings, [])


class TemplateTest(unittest.TestCase):
    def test_generated_cases_forward_the_hooks(self):
        src = FL.render_cases({"kind": "k", "target": "m:C", "prefix": "model.layers.0", "contexts": [1024],
                               "widths": [1]})
        for name in ("def informative(out, with_alt=True)", "def replay_draws_spec(h, meta)", "def set_draw_seeds(replay=None)"):
            self.assertIn(name, src)


if __name__ == "__main__":
    unittest.main()
