"""CPU tests: the router near-tie extra call (``DecoderCases._alt_branch``) leaves a state cache as the step's one
call wrote it.

A Mamba-style state cache is not idempotent: every layer call applies its update to the state it reads. The
near-tie rule runs the native layer once more with the tie's two experts exchanged; on a run of consecutive
steps sharing one cache (``sequence_cases``) that extra call advanced the state twice, and every later step
read the wrong state.
"""

import contextlib
import os
import sys
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

if HAVE_TORCH:
    import cases_vllm as CV  # noqa: E402


class _Tap:
    """The parts of RouterTap that ``_compare_call`` / ``_alt_branch`` use."""
    grouped = False
    buf = object()

    def __init__(self, gaps, bias=None):
        self._gaps, self.bias, self.active, self.on, self.exchanges = list(gaps), bias, False, False, []

    def reset(self):
        pass

    def sync(self):
        pass

    def gaps(self, n, device):
        return torch.tensor(self._gaps[:n], dtype=torch.float32)

    def boundary(self, n):
        return None

    @contextlib.contextmanager
    def exchanged(self, rows, bnd):
        self.exchanges.append(list(rows))
        self.on = True
        try:
            yield
        finally:
            self.on = False


def _cases(gaps, rows=1, bias=None, state=True, multi=True):
    """A DecoderCases whose layer reads a state s, returns [rows, 4] filled with s (+100 while the router is
    exchanged) and advances the state by 1 in place: (cases, args, state tensor, plain KV tensor, call log)."""
    c = CV.DecoderCases("/nonexistent", target="m:C", prefix="model.layers.0", contexts=[1024], widths=[rows])
    c.compare = {"form": "decoder_residual", "router": {"module": "gate", "topk": 4, "tie_rel": 0.02}}
    c.tap = _Tap(gaps, bias)
    st, kvp = torch.full((1, 1, 8), 5.0), torch.zeros(2, 4)
    caches = [types.SimpleNamespace(name="st", geom={"state": True} if state else {}),
              types.SimpleNamespace(name="kv", geom={})]
    c.env = types.SimpleNamespace(caches=caches if multi else None, device="cpu")
    kv = CV.MultiKV({"st": (None, st), "kv": (None, kvp)}, {}, {}, [1], None) if multi else \
        types.SimpleNamespace(cache=st)
    log = []

    def call(args):
        s = float(st.flatten()[0])
        log.append((s, c.tap.on))
        st.add_(1.0)
        kvp.fill_(7.0)           # an attention cache write: the same value every time
        return (torch.full((rows, 4), s + (100.0 if c.tap.on else 0.0)), torch.zeros(rows, 4))

    c.call = call
    c._stream_in = lambda a, kw: torch.zeros(rows, 4)
    return c, ((torch.zeros(rows, 4),), {}, kv), st, kvp, log


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class StateCacheAltBranchTest(unittest.TestCase):
    def test_near_tie_leaves_the_state_one_step_ahead(self):
        c, args, st, kvp, log = _cases([0.0])
        out = c._compare_call(args)
        self.assertEqual(log, [(5.0, False), (5.0, True)])          # the extra call read what the step read
        self.assertTrue(torch.equal(st, torch.full_like(st, 6.0)))  # one step, not two
        self.assertTrue(torch.equal(out[0], torch.full((1, 4), 5.0)))
        self.assertTrue(torch.equal(out[-1], torch.full((1, 4), 105.0)))   # the alternative of THIS step
        self.assertTrue(torch.equal(kvp, torch.full_like(kvp, 7.0)))       # other caches are not touched

    def test_a_run_reads_what_one_call_wrote(self):
        c, args, st, _, log = _cases([0.0])
        first, second = c._compare_call(args), c._compare_call(args)
        self.assertEqual(float(first[0][0, 0]), 5.0)
        self.assertEqual(float(second[0][0, 0]), 6.0)               # step 2 reads step 1's state
        self.assertEqual(float(second[-1][0, 0]), 106.0)
        self.assertTrue(torch.equal(st, torch.full_like(st, 7.0)))

    def test_clear_gap_makes_no_extra_call(self):
        c, args, st, _, log = _cases([0.5])
        out = c._compare_call(args)
        self.assertEqual(log, [(5.0, False)])
        self.assertTrue(torch.equal(st, torch.full_like(st, 6.0)))
        self.assertTrue(torch.isnan(out[-1]).all())

    def test_one_extra_call_per_tied_row_through_the_bias(self):
        c, args, st, _, log = _cases([0.0, 0.0], rows=2, bias=object())
        out = c._compare_call(args)
        self.assertEqual(c.tap.exchanges, [[0], [1]])
        self.assertEqual(log, [(5.0, False), (5.0, True), (5.0, True)])     # each from the step's state
        self.assertTrue(torch.equal(st, torch.full_like(st, 6.0)))
        self.assertTrue(torch.equal(out[-1], torch.full((2, 4), 105.0)))

    def test_without_pre_the_state_is_still_put_back(self):
        c, args, st, _, log = _cases([0.0])
        branch = c.call(args)[0]                                     # the step: 5 -> 6
        c._alt_branch(args, branch, torch.tensor([0.0]))
        self.assertEqual(log, [(5.0, False), (6.0, True)])
        self.assertTrue(torch.equal(st, torch.full_like(st, 6.0)))

    def test_no_state_cache_is_left_alone(self):
        for kw in ({"state": False}, {"multi": False}):
            c, args, st, _, log = _cases([0.0], **kw)
            c._compare_call(args)
            self.assertEqual(log, [(5.0, False), (6.0, True)])              # as before: nothing saved or restored
            self.assertTrue(torch.equal(st, torch.full_like(st, 7.0)))

    def test_carried_form(self):
        c, args, st, _, log = _cases([0.0])
        c.compare = {"form": "carried", "branch": 0, "outputs": [{"rule": "own"}, {"rule": "own"}],
                     "router": {"module": "gate", "topk": 4, "tie_rel": 0.02}}
        out = c._compare_call(args)
        self.assertEqual(log, [(5.0, False), (5.0, True)])
        self.assertTrue(torch.equal(st, torch.full_like(st, 6.0)))
        self.assertTrue(torch.equal(out[-1], torch.full((1, 4), 105.0)))

    def test_an_extra_call_that_raises_still_puts_the_state_back(self):
        c, args, st, _, log = _cases([0.0])
        step = c.call

        def call(a):
            if c.tap.on:
                st.add_(50.0)
                raise RuntimeError("the exchanged call failed")
            return step(a)

        c.call = call
        with self.assertRaises(RuntimeError):
            c._compare_call(args)
        self.assertTrue(torch.equal(st, torch.full_like(st, 6.0)))          # what the step's one call wrote

    def test_graph_replay_alternative_reads_the_replayed_state(self):
        """``replay``: per case ``fill`` -> one replay (``run``) -> ``read_out``; the near-tie extra call of
        ``read_out`` reads the state that replay read and leaves the state one replay ahead."""
        c, args, st, _, log = _cases([0.0])
        kv = args[2]
        c.env.ref = {"steps": [{"args": [torch.zeros(1, 4)], "kwargs": {}, "out": None}]}
        c.env.prepare_graph = lambda k: k
        c.env.forward = lambda k, *a, **kw: c.call((a, kw, k))
        c.sigs = lambda: [("w1_ctx1024", 1, 1024, [0])]
        c.args = lambda s, kv_=None: ((torch.zeros(1, 4),), {}, kv)
        c.ref_out = lambda s: (torch.zeros(1, 4), torch.zeros(1, 4))
        c.random_args = lambda s, g, kv=None: ((torch.randn(1, 4, generator=g),), {}, kv)
        c.replay_draws = 3
        r = c.replay(None, {})
        r["fill"](r["cases"][0])
        for _ in range(4):                      # warm-ups and the capture call
            r["run"]()
        for case in r["cases"]:
            r["fill"](case)
            before, n0 = float(st.flatten()[0]), len(log)
            r["run"]()
            out = r["read_out"]()
            self.assertEqual(log[n0:], [(before, False), (before, True)])   # the extra call read the same state
            self.assertEqual(float(st.flatten()[0]), before + 1.0)          # one replay = one step
            self.assertEqual(float(out[0].flatten()[0]), before)
            self.assertEqual(float(out[-1].flatten()[0]), before + 100.0)   # the alternative of THIS replay

if __name__ == "__main__":
    unittest.main()
