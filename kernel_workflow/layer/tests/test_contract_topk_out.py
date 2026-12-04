"""U3 review fixes on the CPU (synthetic tensors):

* contract_stage.run_layer judges LAYER's ``topk_out`` item of a layer that returns its own top-k (the Contract phase
  never lets the returned top-k through unchecked: a corrupted / dropped / missing / copied reference fails);
* the consumer layers of the returned top-k resolve from the model config without SGLang (indexer_types), and an
  unresolved consumer list is refused by verify_freeze and reported by the contract draft;
* the top-k harness is chosen only for layers that return their own top-k by the config (a passthrough / top-k-less
  layer of the same class keeps the framework's harness: a re-freeze of dense / moe_shared reproduces its artefacts).
"""

import importlib
import os
import shutil
import sys
import tempfile
import types
import unittest
import unittest.mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

DECL = {"form": "sequence_positions", "rule": "sorted_rows_negative_last", "width": 4,
        "consumer": {"arg": "prev_topk_indices", "layers": [7, 8, 9]}}
GLM = {"num_hidden_layers": 12, "architectures": ["GlmMoeDsaForCausalLM"],
       "indexer_types": ["full"] * 3 + (["shared"] * 3 + ["full"]) * 2}
NO_SGL = {"sglang.srt.configs.model_config": None}


def _imp(name):
    return importlib.import_module(name)


class _S:
    """A captured layer task as run_layer sees it: rank 0's (branch, residual) and the own top-k positions."""

    def __init__(self, cmp, steps=3, own=True):
        g = torch.Generator().manual_seed(0)
        self.meta = {"tp": 1, "compare": cmp}
        self._steps = []
        for i in range(steps):
            h, r = torch.randn(2, 8, generator=g), torch.randn(2, 8, generator=g)
            b = torch.randn(2, 8, generator=g)
            st = {"args": [None, h, r], "kwargs": {}, "out": (b, r + h + b), "extra": {}}
            if own:
                st["extra"]["topk_out"] = {"kind": "own", "positions": torch.tensor(
                    [[0, 1, 3, 5], [2, 4, -1, -1]], dtype=torch.int32)}
            self._steps.append(st)

    def step(self, rank, i):
        return self._steps[i]


def _layer(topk=lambda cap: cap.clone(), item=True, tamper=None):
    def fn(S, i):
        st = S.step(0, i)
        out = [(0, "branch", st["out"][0].double(), st["out"][0]),
               (0, "residual", st["out"][1].double(), st["out"][1])]
        cap = ((st.get("extra") or {}).get("topk_out") or {}).get("positions")
        if item:
            out.append((0, "topk_out", topk(cap) if cap is not None else None, cap))
        return out
    return fn


@unittest.skipUnless(torch is not None, "torch")
class RunLayerTopkOutTest(unittest.TestCase):
    def setUp(self):
        self.CS = _imp("contract_stage")
        self.cmp = {"form": "decoder_residual", "hidden_arg": 1, "residual_arg": 2, "unit": 2.0 ** -8}
        p = unittest.mock.patch.object(self.CS, "native_aux",
                                       lambda S, i, cmp: (S.step(0, i)["args"][1].double()
                                                          + S.step(0, i)["args"][2].double(),
                                                          torch.full((2,), float("nan"), dtype=torch.float64)))
        p.start()
        self.addCleanup(p.stop)

    def run_(self, fn, own=True, decl=True, tol=0.02, cmp=None):
        c = dict(cmp or self.cmp, **({"topk_out": DECL} if decl else {}))
        return self.CS.run_layer(_S(c, own=own), fn, tol, range(3))

    def test_correct_reference_passes_and_is_counted(self):
        r = self.run_(_layer())
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["topk_out"], {"judged": 3, "bad_steps": 0, "first_bad": None})
        # the membership is judged, not the order of the reference row (re-canonicalised like the UT)
        r = self.run_(_layer(lambda c: c.flip(-1).contiguous()))
        self.assertTrue(r["ok"], r)

    def test_corrupted_or_dropped_reference_fails_at_every_tol(self):
        def corrupt(c):
            t = c.clone()
            t[0, 1] = 2      # replace an index (2 is not in row 0)
            return t

        def drop(c):
            t = c.clone()
            t[1, 1] = -1     # drop an index
            return t
        for f in (corrupt, drop):
            for tol in (0.02, 10.0):
                r = self.run_(_layer(f), tol=tol)
                self.assertFalse(r["ok"], (f.__name__, tol))
                self.assertEqual(r["errors"], [])
                self.assertEqual(len(r["failures"]), 3)
                self.assertEqual(r["failures"][0]["output"], "layer topk_out")
                self.assertEqual(r["failures"][0]["bad_rows"], 1)
                self.assertAlmostEqual(r["max_err"], 1.5)
                self.assertEqual(r["topk_out"]["bad_steps"], 3)
        r = self.run_(_layer(drop))
        self.assertEqual(r["topk_out"]["first_bad"]["missing"], [4])

    def test_foreign_sentinel_or_shape_mismatch_fails(self):
        r = self.run_(_layer(lambda c: torch.where(c == 3, torch.full_like(c, -2), c)))
        self.assertFalse(r["ok"])
        r = self.run_(_layer(lambda c: c[:, :3].clone()))
        self.assertFalse(r["ok"])
        self.assertAlmostEqual(r["max_err"], 2.0)

    def test_missing_none_or_copied_reference_is_an_error(self):
        for fn, why in ((_layer(item=False), "yields 0 rank-0 'topk_out' items"),
                        (_layer(lambda c: None), "NoneType, not an integer"),
                        (_layer(lambda c: c), "shares its storage"),
                        (_layer(lambda c: c[:, :]), "shares its storage"),
                        (_layer(lambda c: c.float()), "not an integer")):
            r = self.run_(fn)
            self.assertFalse(r["ok"], why)
            self.assertEqual(r["cases"], 0)
            self.assertIn(why, r["errors"][0])

    def test_no_captured_own_topk_is_an_error(self):
        r = self.run_(_layer(lambda c: torch.zeros(2, 4, dtype=torch.int32)), own=False)
        self.assertFalse(r["ok"])
        self.assertIn("no own returned top-k", r["errors"][0])

    def test_without_declaration_unchanged(self):
        """A layer that returns no own top-k (every task before U3): the item is not read, nothing new reported."""
        r = self.run_(_layer(item=False), own=False, decl=False)
        self.assertTrue(r["ok"], r)
        self.assertNotIn("topk_out", r)
        r = self.run_(_layer(lambda c: None), decl=False)
        self.assertTrue(r["ok"], r)

    def test_branch_failure_still_reported_with_a_good_topk(self):
        def fn(S, i):
            out = _layer()(S, i)
            out[0] = (0, "branch", out[0][2] * 2, out[0][3])
            return out
        r = self.run_(fn)
        self.assertFalse(r["ok"])
        self.assertEqual(r["failures"][0]["output"], "layer")
        self.assertEqual(r["topk_out"]["bad_steps"], 0)

    def test_declared_with_another_form_is_refused(self):
        r = self.CS.run_layer(_S({"form": "carried", "topk_out": DECL}), _layer(), 0.02, range(3))
        self.assertFalse(r["ok"])
        self.assertIn("decoder_residual only", r["errors"][0])


class ConsumersAndHarnessTest(unittest.TestCase):
    def setUp(self):
        self.FL = _imp("freeze_layer")

    def test_consumers_resolve_from_the_config_without_sglang(self):
        with unittest.mock.patch.dict(sys.modules, NO_SGL):
            self.assertEqual(self.FL.topk_consumers(GLM, [6]), [7, 8, 9])
            self.assertEqual(self.FL.topk_consumers(GLM, [2, 6, 10]), [3, 4, 5, 7, 8, 9])
            pat = {"num_hidden_layers": 6, "index_topk_pattern": "FFSSFS"}
            self.assertEqual(self.FL.topk_consumers(pat, [1]), [2, 3])
            self.assertIsNone(self.FL.topk_consumers({"num_hidden_layers": 12, "index_topk_freq": 4}, [6]))
            # SGLang's order: an explicit indexer_types list wins over cli_factor; cli_factor alone is not resolved
            self.assertEqual(self.FL.topk_consumers({"num_hidden_layers": 12, "cli_factor": 2,
                                                     "indexer_types": GLM["indexer_types"]}, [6]), [7, 8, 9])
            self.assertIsNone(self.FL.topk_consumers({"num_hidden_layers": 12, "cli_factor": 2}, [6]))

    def test_real_glm53_config_without_sglang(self):
        p = "/nfs/data/GLM-5.3-Quark-MXFP4-AttnFP8/config.json"
        if not os.path.isfile(p):
            self.skipTest("no GLM-5.3 config on this host")
        cfg = self.FL._model_config(os.path.dirname(p))
        with unittest.mock.patch.dict(sys.modules, NO_SGL):
            got = self.FL.topk_consumers(cfg, [6, 10, 74])
            self.assertEqual(got[:6], [7, 8, 9, 11, 12, 13])
            self.assertEqual(got[-3:], [75, 76, 77])
            self.assertEqual(self.FL.topk_consumers(cfg, [2]), [3, 4, 5])
            self.assertEqual(self.FL.topk_consumers(cfg, [1]), [])
            self.assertIs(self.FL.returns_own_topk(cfg, [1]), False)
            self.assertIs(self.FL.returns_own_topk(cfg, [3, 4, 5, 7]), False)
            self.assertIs(self.FL.returns_own_topk(cfg, [6, 10, 74]), True)
            self.assertIs(self.FL.returns_own_topk(cfg, [2]), True)

    def test_returns_own_topk(self):
        with unittest.mock.patch.dict(sys.modules, NO_SGL):
            self.assertIs(self.FL.returns_own_topk(GLM, [1]), False)     # full, next full: (out, None)
            self.assertIs(self.FL.returns_own_topk(GLM, [3, 4, 5]), False)  # shared: passthrough
            self.assertIs(self.FL.returns_own_topk(GLM, [6, 10]), True)
            self.assertIs(self.FL.returns_own_topk(GLM, [1, 2]), True)
            self.assertIsNone(self.FL.returns_own_topk({"num_hidden_layers": 12}, [6]))

    def test_sglang_rule_wins_when_it_imports(self):
        mod = types.ModuleType("sglang.srt.configs.model_config")
        mod.dsa_layer_skips_topk = lambda cfg, j: j % 2 == 1
        mods = {n: types.ModuleType(n) for n in ("sglang", "sglang.srt", "sglang.srt.configs")}
        mods[mod.__name__] = mod
        with unittest.mock.patch.dict(sys.modules, mods):
            self.assertEqual(self.FL.topk_consumers(GLM, [6]), [7])
            self.assertIs(self.FL.skips_topk({}, 3), True)

    def _harness(self, indices, takes=True):
        fz = types.SimpleNamespace(fw=types.SimpleNamespace(name="sglang"),
                                   spec={"target": "os.path:join", "index": indices[0], "layer_indices": indices,
                                         "model": "/m"})
        with unittest.mock.patch.object(self.FL, "takes_prev_topk", lambda cls: takes), \
                unittest.mock.patch.object(self.FL, "_model_config", lambda m: dict(GLM)), \
                unittest.mock.patch.dict(sys.modules, NO_SGL):
            return self.FL.Driver._decide_topk_harness(fz)

    def test_harness_only_for_layers_that_return_their_own_topk(self):
        self.assertIsNone(self._harness([1]))            # GLM-5.3 dense: same class, no own top-k
        self.assertIsNone(self._harness([3, 4, 5, 7]))   # moe_shared: passthrough
        self.assertEqual(self._harness([6, 10]), "cases_sglang_topk")
        self.assertEqual(self._harness([2]), "cases_sglang_topk")
        self.assertIsNone(self._harness([6], takes=False))
        fz = types.SimpleNamespace(fw=types.SimpleNamespace(name="sglang"),
                                   spec={"target": "os.path:join", "index": 6, "model": "/m"})
        with unittest.mock.patch.object(self.FL, "takes_prev_topk", lambda cls: True), \
                unittest.mock.patch.object(self.FL, "_model_config", lambda m: {"num_hidden_layers": 12}), \
                unittest.mock.patch.dict(sys.modules, NO_SGL):
            # unresolved by the config: the safe side (the harness), as the signature alone chose before
            self.assertEqual(self.FL.Driver._decide_topk_harness(fz), "cases_sglang_topk")


class UnresolvedConsumerTest(unittest.TestCase):
    def test_verify_freeze_refuses_an_unnamed_consumer(self):
        VF = _imp("verify_freeze")
        task = tempfile.mkdtemp()
        try:
            meta = {"framework": {"name": "sglang"}, "compare": {"form": "decoder_residual"}}
            for layers, bad in (([7, 8, 9], False), ([], False), (None, True)):
                d = dict(DECL, consumer={"arg": "prev_topk_indices", "layers": layers})
                rep = VF.Report()
                VF.check_topk_out(task, dict(meta, compare={"form": "decoder_residual", "topk_out": d}), rep)
                self.assertEqual(any("consumer.layers is unresolved" in e for e in rep.errors), bad, layers)
        finally:
            shutil.rmtree(task)

    def test_contract_draft_reports_an_unnamed_consumer(self):
        CD = _imp("contract_draft")
        self.assertIsNone(CD.topk_consumer_problem(None))
        self.assertIsNone(CD.topk_consumer_problem(DECL))
        msg = CD.topk_consumer_problem(dict(DECL, consumer={"arg": "prev_topk_indices", "layers": None}))
        self.assertIn("names no consumer layers", msg)


if __name__ == "__main__":
    unittest.main()
