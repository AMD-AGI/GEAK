"""W4.3: ``@allreduce.round`` of an all-reduce stage WITHOUT a template, fitted run-locally (contract_fit.py), the
reference bound to stages.json without editing it (ref_stage_lib.round_to of an L.allreduce result), check-refs'
``ar_evidence`` record and the discriminator between trunc and rne (contract_stage.AR_RULE).

The synthetic layer (torch, CPU): one TP2 row-parallel projection ``proj`` (tp 2, ``allreduce.round`` "trunc", no
template) whose captured output is the exact sum of the partials rounded to bf16 by RNE or by truncation, after a
relative noise (the model error of a real stage). The stdlib parts (decision rule, triggers, stage lookup) run
without torch."""

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
KNOWLEDGE = os.path.join(os.path.dirname(_HERE), "knowledge")
sys.path.insert(0, SCRIPTS)

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

import contract_fit as CF  # noqa: E402
import contract_stage as CS  # noqa: E402
import ref_stage_lib as L  # noqa: E402

H, T, TP, STEPS = 64, 8, 2, 3
AR = "@allreduce.round"

# {proj_def}: the stage function (named like the stage, as every drafted ref_stages.py does) or nothing;
# {check_body}: how the check computes the stage
REFS = '''
import json
import os
import ref_stage_lib as L

_STAGES = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stages.json")))


def proj(X, W):
    parts = [L.linear(X[q], W(q)) for q in sorted(X)]
    return L.round_to({ar_expr}, "bf16", {literal!r})


def _ref(S, i, X):
    {check_body}


def _proj(S, i):
    X = {{r: S.boundary(r, i, "proj")["args"][0] for r in S.ranks}}
    y = _ref(S, i, X)
    for r in S.ranks:
        yield r, "out", y, S.boundary(r, i, "proj")["out"]


def _layer(S, i):
    X = {{r: S.step(r, i)["args"][0] for r in S.ranks}}
    y = _ref(S, i, X)
    for r in S.ranks:
        yield r, "out", y, S.step(r, i)["out"]


CHECKS = {{"proj": {{"stages": ["proj"], "run": _proj}}}}
LAYER = _layer

STAGE_IO = {{
    "proj": {{"inputs": lambda S, i, r: {{"x": S.boundary(r, i, "proj")["args"][0]}},
             "ref": lambda S, i, X, r: _ref(S, i, {{q: X[q]["x"] for q in X}}),
             "native": lambda layer, x: layer.proj(x)}},
}}
'''

NAMED = 'return proj(X, lambda q: S.w(q, "proj.weight"))'
# the all-reduce inline in a helper no stage is named after: only the runner's context (the check covers one
# all-reduce stage) finds the stage
INLINE = ('return L.round_to(L.allreduce([L.linear(X[q], S.w(q, "proj.weight")) for q in sorted(X)]), "bf16", '
          '{literal!r})')


def kn_hashes():
    out = {}
    for root, dirs, files in os.walk(KNOWLEDGE):
        for f in files + [d + "/" for d in dirs]:
            p = os.path.join(root, f.rstrip("/"))
            rel = os.path.relpath(p, KNOWLEDGE) + ("/" if f.endswith("/") else "")
            if f.endswith("/"):
                out[rel] = "dir"
            else:
                with open(p, "rb") as fh:
                    out[rel] = hashlib.sha256(fh.read()).hexdigest()
    return out


def _trunc(t):
    return (t.to(torch.float32).contiguous().view(torch.int32) & ~0xFFFF).view(torch.float32).to(torch.bfloat16)


def make_fixture(root, capture="rne", noise=2e-4, tol=0.02, current="trunc", seed=0, bias=0.0):
    """(task, contract): ``proj`` captured as ``capture``(sum * (1 + bias + noise * N(0, 1))) on every rank
    (``bias`` > 0: the reference sum is smaller in magnitude than the captured one's)."""
    task = os.path.join(root, "layers", "t_task")
    contract = os.path.join(root, "contracts", "k")
    os.makedirs(contract)
    g = torch.Generator().manual_seed(seed)
    pw = [(torch.randn(H, H, generator=g) / 8).to(torch.bfloat16) for _ in range(TP)]
    steps = [[] for _ in range(TP)]
    for i in range(STEPS):
        x = torch.randn(T, H, generator=g).to(torch.bfloat16)
        total = sum(x.double() @ w.double().t() for w in pw)
        noisy = total * (1 + bias + noise * torch.randn(total.shape, generator=g, dtype=torch.float64))
        out = noisy.to(torch.float32).to(torch.bfloat16) if capture == "rne" else _trunc(noisy)
        for r in range(TP):
            steps[r].append({"args": [x.clone()], "kwargs": {}, "out": out.clone(), "extra": {},
                             "boundaries": {"proj": [{"args": [x.clone()], "kwargs": {}, "out": out.clone()}]}})
    for d in ("reference_io", "layer_weights"):
        os.makedirs(os.path.join(task, d))
    for r in range(TP):
        torch.save({"layer": "m:L", "boundaries": ["proj"], "steps": steps[r]},
                   os.path.join(task, "reference_io", f"rank{r}.pt"))
        torch.save({"params": {"proj.weight": pw[r]}, "buffers": {}, "attrs": {}, "deep": {}},
                   os.path.join(task, "layer_weights", f"rank{r}.pt"))
    CS._write_json(os.path.join(task, "meta.json"), {
        "tp": TP, "tol": tol, "framework": {"name": "vllm", "version": "9.9.9", "src_commit": "abcdef1234567"},
        "numerics": {"baseline_noise": {"max_rel_err": 0.0}}})
    write_stages(contract, current=current, tol=tol)
    CS._write_json(os.path.join(contract, "draft_report.json"),
                   {"backends": {"ar": "aiter_custom", "ar_round": "trunc", "ar_round_source": "backend_table_derived"}})
    return task, contract


def write_stages(contract, current="trunc", tol=0.02, draft=True):
    doc = {"numerics": {"layer_derived": max(0.05, 2 * tol)},
           "stages": [{"id": "proj", "tp": TP, "allreduce": {"round": current}, "numerics": {"out": {"tol": tol}},
                       "inputs": [{"name": "x"}], "outputs": [{"name": "out"}], "note": "row-parallel projection"}]}
    CS._write_json(os.path.join(contract, "stages.json"), doc)
    if draft:
        CS._write_json(os.path.join(contract, CS.DRAFT_STAGES), doc)


def write_refs(contract, literal="trunc", check_body=NAMED, ar_expr="L.allreduce(parts)"):
    with open(os.path.join(contract, "ref_stages.py"), "w") as fh:
        fh.write(REFS.format(literal=literal, check_body=check_body.format(literal=literal), ar_expr=ar_expr))


def read(path):
    with open(path, "rb") as fh:
        return fh.read()


# ---------------------------------------------------------------------------
# stdlib
# ---------------------------------------------------------------------------

class DecisionRuleTest(unittest.TestCase):
    def test_threshold(self):
        self.assertEqual(CS.ar_decision(0, 0), "inconclusive")
        self.assertEqual(CS.ar_decision(99, 0), "inconclusive")             # too few discordant elements
        self.assertEqual(CS.ar_decision(100, 0), "rne")
        self.assertEqual(CS.ar_decision(0, 100), "trunc")
        # 5 sigma: |n_r - n_t| >= 5 sqrt(n_r + n_t)
        d = 400
        need = 5 * math.sqrt(d)                                              # 100
        self.assertEqual(CS.ar_decision(250, 150), "rne")                    # 100 >= 100
        self.assertEqual(CS.ar_decision(249, 151), "inconclusive")           # 98 < 100
        self.assertEqual(need, 100)

    def test_ar_stage_ids(self):
        doc = {"stages": [{"id": "a", "tp": 4, "allreduce": {"round": "trunc"}},
                          {"id": "b", "tp": 1, "allreduce": {"round": "trunc"}},
                          {"id": "c", "tp": 4},
                          {"id": "d", "tp": 4, "allreduce": {"round": "rne"}, "replaced_by": ["d1"]},
                          {"id": "e", "tp": "x", "allreduce": {"round": "rne"}}]}
        self.assertEqual(CS.ar_stage_ids(doc), ["a"])

    def test_triggers(self):
        by_id = {"a": {"id": "a", "allreduce": {"round": "trunc"}}, "b": {"id": "b", "allreduce": {"round": "rne"}},
                 "c": {"id": "c", "allreduce": {"round": "trunc"}}}
        rc = {"ar_evidence": {"a": {"decision": "rne"}, "b": {"decision": "rne"}, "c": {"decision": "inconclusive"},
                              "z": {"decision": "rne"}}}
        self.assertEqual(CF._ar_evidence_triggers(rc, by_id), {"a": "rne"})
        self.assertEqual(CF._ar_evidence_triggers({}, by_id), {})
        self.assertEqual(CF._ar_evidence_triggers(None, by_id), {})

    def test_ar_only(self):
        self.assertTrue(CF._ar_only({"id": "a", "tp": 2, "allreduce": {"round": "trunc"}}))
        self.assertFalse(CF._ar_only({"id": "a", "tp": 2, "allreduce": {"round": "trunc"},
                                      "template": {"op": "linear"}}))
        self.assertFalse(CF._ar_only({"id": "a", "tp": 1, "allreduce": {"round": "trunc"}}))
        self.assertFalse(CF._ar_only({"id": "a", "tp": 2}))


class BiasControlStdlibTest(unittest.TestCase):
    """Cross-review fix: trunc(x) == rne(x - 0.5 ulp), so the sign test is decided only when the implied reference
    bias is near zero under exactly one rounding (contract_stage.ar_decide)."""

    @staticmethod
    def rec(n_rne, n_trunc, m, n=1000, spread=0.0, mant=(1.25, 1.75)):
        """An evidence record with mean signed deviation ``m`` (ulps), its two mantissa halves at
        ``m -/+ spread / 2`` (implied biases: b_lo - b_hi == ``spread``) with mean mantissas ``mant``."""
        h = n // 2
        return {"rne_only": n_rne, "trunc_only": n_trunc, "bias_n": n, "bias_sum": m * n,
                "bias_lo_n": h, "bias_lo_sum": (m - spread / 2) * h, "bias_hi_n": n - h,
                "bias_hi_sum": (m + spread / 2) * (n - h),
                "bias_lo_mant_sum": mant[0] * h, "bias_hi_mant_sum": mant[1] * (n - h)}

    def test_implied_bias(self):
        self.assertEqual(CS.ar_implied_bias(-500.0, 1000), {"rne": 0.5, "trunc": 0.0})
        self.assertEqual(CS.ar_implied_bias(0.0, 1000), {"rne": -0.0, "trunc": -0.5})
        self.assertIsNone(CS.ar_implied_bias(0.0, 0))
        self.assertIsNone(CS.ar_implied_bias(None, None))
        self.assertIsNone(CS.ar_implied_bias(float("nan"), 3))

    def test_decide(self):
        d = CS.ar_decide_record(self.rec(1000, 50, 0.0))                     # clean rne
        self.assertEqual((d["decision"], d["decision_reason"], d["sign_test"]), ("rne", "decisive", "rne"))
        d = CS.ar_decide_record(self.rec(50, 1000, -0.5))                    # clean trunc
        self.assertEqual((d["decision"], d["decision_reason"]), ("trunc", "decisive"))
        self.assertAlmostEqual(d["implied_bias"]["trunc"], 0.0)
        self.assertAlmostEqual(d["implied_bias"]["rne"], 0.5)
        # the sign test says rne, but its implied bias is 0.3 ulp: a biased reference can do that
        d = CS.ar_decide_record(self.rec(1000, 50, -0.3))
        self.assertEqual((d["decision"], d["decision_reason"], d["sign_test"]), ("inconclusive", "bias-confounded",
                                                                                 "rne"))
        self.assertAlmostEqual(d["implied_bias"]["rne"], 0.3)
        self.assertAlmostEqual(d["implied_bias"]["trunc"], -0.2)
        # the edges: |b| <= 0.125 under the decided rounding, >= 0.375 under the other
        self.assertEqual(CS.ar_decide_record(self.rec(1000, 50, -0.125))["decision"], "rne")
        self.assertEqual(CS.ar_decide_record(self.rec(1000, 50, -0.126))["decision"], "inconclusive")
        self.assertEqual(CS.ar_decide_record(self.rec(50, 1000, -0.375))["decision"], "trunc")
        self.assertEqual(CS.ar_decide_record(self.rec(50, 1000, -0.374))["decision"], "inconclusive")
        # a sign test against the implied biases (rne said, trunc's bias is zero): never decided
        self.assertEqual(CS.ar_decide_record(self.rec(1000, 50, -0.5))["decision_reason"], "bias-confounded")
        # a relative bias: the two mantissa halves imply different biases
        self.assertEqual(CS.ar_decide_record(self.rec(1000, 50, 0.0, spread=0.0625))["decision"], "rne")
        d = CS.ar_decide_record(self.rec(1000, 50, 0.0, spread=0.07))
        self.assertEqual((d["decision"], d["decision_reason"]), ("inconclusive", "bias-confounded"))
        self.assertAlmostEqual(d["bias_spread"], 0.07)
        # the sign test alone undecided: that reason; no bias estimate: inconclusive
        self.assertEqual(CS.ar_decide_record(self.rec(249, 151, 0.0))["decision_reason"], "sign-test")
        d = CS.ar_decide(1000, 50)
        self.assertEqual((d["decision"], d["decision_reason"], d["implied_bias"]),
                         ("inconclusive", "no-bias-estimate", None))
        r = self.rec(1000, 50, 0.0)
        r["bias_hi_n"] = 0
        self.assertEqual(CS.ar_decide_record(r)["decision_reason"], "no-bias-estimate")
        self.assertIn("bias-confounded", CS.AR_RULE)

    def test_spread_needs_populated_and_separated_halves(self):
        """Round-2 review (LOW): one element per mantissa half, or captured values in a narrow mantissa band, leave
        the spread test without power against a relative bias: no-bias-estimate."""
        self.assertEqual(CS.AR_BIAS_MIN_HALF, 100)
        self.assertAlmostEqual(CS.AR_BIAS_MANT_SEP, 0.25)
        d = CS.ar_decide_record(self.rec(1000, 50, 0.0))
        self.assertAlmostEqual(d["mant_sep"], 0.5 / 1.5)
        self.assertEqual(d["decision"], "rne")
        r = self.rec(1000, 50, 0.0)                                         # 1 element in the upper half
        r.update(bias_hi_n=1, bias_hi_sum=0.0, bias_hi_mant_sum=1.75, bias_lo_n=999, bias_lo_sum=0.0,
                 bias_lo_mant_sum=1.25 * 999)
        d = CS.ar_decide_record(r)
        self.assertEqual((d["decision"], d["decision_reason"]), ("inconclusive", "no-bias-estimate"), d)
        for k in (99, 100):                                                 # the edge
            r.update(bias_hi_n=k, bias_hi_mant_sum=1.75 * k)
            self.assertEqual(CS.ar_decide_record(r)["decision"], "rne" if k == 100 else "inconclusive", k)
        d = CS.ar_decide_record(self.rec(1000, 50, 0.0, mant=(1.45, 1.55)))  # narrow band: sep 0.1 / 1.5
        self.assertEqual((d["decision"], d["decision_reason"]), ("inconclusive", "no-bias-estimate"), d)
        self.assertAlmostEqual(d["mant_sep"], 0.1 / 1.5)
        # the edge: (hi - lo) / mean == 0.25 decides, below does not
        self.assertEqual(CS.ar_decide_record(self.rec(1000, 50, 0.0, mant=(1.3, 1.675)))["decision"], "rne")
        self.assertEqual(CS.ar_decide_record(self.rec(1000, 50, 0.0, mant=(1.3, 1.67)))["decision"], "inconclusive")
        r = self.rec(1000, 50, 0.0)                                         # no mantissa sums (a round-1 record)
        del r["bias_lo_mant_sum"], r["bias_hi_mant_sum"]
        self.assertEqual(CS.ar_decide_record(r)["decision_reason"], "no-bias-estimate")
        self.assertIsNone(CS.ar_decide_record(r)["mant_sep"])
        # the sign test's own reason still comes first
        self.assertEqual(CS.ar_decide_record(self.rec(249, 151, 0.0, mant=(1.45, 1.55)))["decision_reason"],
                         "sign-test")
        self.assertIn("no-bias-estimate", CS.AR_RULE)

    def test_trigger_re_decides_a_record_with_counts(self):
        by_id = {"a": {"id": "a", "allreduce": {"round": "trunc"}}}
        old = {"decision": "rne", "rne_only": 1000, "trunc_only": 50}         # written before the bias control
        self.assertEqual(CF._ar_evidence_triggers({"ar_evidence": {"a": old}}, by_id), {})
        ok = dict(self.rec(1000, 50, 0.0), decision="rne")
        self.assertEqual(CF._ar_evidence_triggers({"ar_evidence": {"a": ok}}, by_id), {"a": "rne"})
        biased = dict(self.rec(1000, 50, -0.3), decision="rne")
        self.assertEqual(CF._ar_evidence_triggers({"ar_evidence": {"a": biased}}, by_id), {})
        narrow = dict(self.rec(1000, 50, 0.0, mant=(1.45, 1.55)), decision="rne")
        self.assertEqual(CF._ar_evidence_triggers({"ar_evidence": {"a": narrow}}, by_id), {})


class StageLookupTest(unittest.TestCase):
    """ref_stage_lib.ar_stage_of: the enclosing ``def <stage id>`` of the module's _STAGES, else the runner's
    context with exactly one all-reduce stage."""

    DOC = {"stages": [{"id": "attn", "tp": 4, "allreduce": {"round": "trunc"}},
                      {"id": "experts_ar", "tp": 4, "allreduce": {"round": "rne"}}, {"id": "norm"}]}

    def _module(self, doc):
        g = {"_STAGES": doc, "L": L}
        exec("def attn():\n    return helper()\n"
             "def helper():\n    return L.ar_stage_of()\n"
             "def experts_ar():\n    return L.ar_stage_of()\n"
             "def norm():\n    return L.ar_stage_of()\n", g)
        return g

    def test_enclosing_stage_function(self):
        g = self._module(self.DOC)
        sid, op = g["attn"]()                        # through a helper: the nearest stage-named frame
        self.assertEqual(sid, "attn")
        self.assertEqual(op.allreduce_round(sid), "trunc")
        self.assertEqual(g["experts_ar"]()[0], "experts_ar")
        self.assertIsNone(g["norm"]())               # no allreduce.round: not an all-reduce stage

    def test_runner_context_fallback(self):
        g = self._module({"stages": []})             # the module's stages name nothing
        self.assertIsNone(g["norm"]())
        with L.ar_context(self.DOC, ["experts_ar", "norm"]):
            self.assertEqual(g["norm"]()[0], "experts_ar")
        with L.ar_context(self.DOC):                 # LAYER: two all-reduce stages are ambiguous
            self.assertIsNone(g["norm"]())
        with L.ar_context(self.DOC, ["norm"]):
            self.assertIsNone(g["norm"]())
        self.assertEqual(L._AR_CTX, [])

    def test_the_walk_stops_at_a_non_all_reduce_stage(self):
        """Negative control (review): an all-reduce result rounded inside ANOTHER stage's function (a downstream
        norm) is not the all-reduce stage's output: no binding, and the runner's context is not consulted."""
        one = {"stages": [{"id": "o_proj_ar", "tp": 4, "allreduce": {"round": "trunc"}}, {"id": "post_norm"}]}
        g = {"_STAGES": one, "L": L}
        exec("def post_norm():\n    return helper()\n"
             "def helper():\n    return L.ar_stage_of()\n"
             "def o_proj_ar():\n    return post_norm()\n", g)
        self.assertIsNone(g["post_norm"]())
        self.assertIsNone(g["o_proj_ar"]())          # the innermost stage frame (post_norm) decides
        with L.ar_context(one):                      # one all-reduce stage in LAYER: still not bound
            self.assertIsNone(g["post_norm"]())
        with L.ar_context(one, ["o_proj_ar", "post_norm"]):
            self.assertIsNone(g["post_norm"]())
        with L.ar_context(one):                      # positive control: no stage frame at all -> the context
            self.assertEqual(g["helper"]()[0], "o_proj_ar")


class ReviewFixesStdlibTest(unittest.TestCase):
    """check-refs' literal warning after a fit, _skipped_record's pre-W4.3 version_mismatch, ArEvidence never
    raising."""

    NOTES = {"literal_differs": {"proj": ("trunc", "rne")}, "unresolved": 0}

    def test_literal_warning_suppressed_when_the_fit_records_the_move(self):
        base = {"id": "proj", "tp": 2, "allreduce": {"round": "rne"}}
        self.assertEqual(len(CS.ar_binding_warnings(self.NOTES, {"stages": [base]})), 1)
        self.assertEqual(len(CS.ar_binding_warnings(self.NOTES)), 1)
        fitted = json.loads(json.dumps(base))
        fitted["allreduce"]["fit"] = {"by": "fit-params", "fields": {AR: {"from": "trunc", "to": "rne"}}}
        self.assertEqual(CS.ar_binding_warnings(self.NOTES, {"stages": [fitted]}), [])
        tmpl = dict(base, template={"op": "linear", "fit": {"fields": {AR: {"from": "trunc", "to": "rne"}}}})
        self.assertEqual(CS.ar_binding_warnings(self.NOTES, {"stages": [tmpl]}), [])
        other = json.loads(json.dumps(fitted))   # the fit moved another value than the literal: still warned
        other["allreduce"]["fit"]["fields"][AR]["from"] = "rne_x"
        self.assertEqual(len(CS.ar_binding_warnings(self.NOTES, {"stages": [other]})), 1)

    def test_skipped_record_version_mismatch_is_the_pre_w43_expression(self):
        from types import SimpleNamespace
        F = SimpleNamespace(ar_info={"table": "vllm/tp_all_reduce"}, plan=[("c", ["s"], None, None)],
                            version_mismatch=[{"table": None, "stages": []}])
        st = {"id": "s", "template": {"op": "rmsnorm", "op_params": {"eps": 1e-6}}}       # no backend
        rec = CF._skipped_record(st, F, "s")
        self.assertIs(rec["version_mismatch"], True)          # any(table == None), as before W4.3
        self.assertEqual(rec["op"], "rmsnorm")
        self.assertIsNone(rec["backend"])
        st["template"]["backend"] = "vllm/x"
        self.assertIs(CF._skipped_record(st, F, "s")["version_mismatch"], False)
        F.version_mismatch = [{"table": "vllm/tp_all_reduce", "stages": []}]
        ar = {"id": "a", "tp": 2, "allreduce": {"round": "trunc"}}
        self.assertIs(CF._skipped_record(ar, F, "a")["version_mismatch"], True)
        F.version_mismatch = [{"table": "other", "stages": ["a"]}]
        self.assertIs(CF._skipped_record(ar, F, "a")["version_mismatch"], True)
        F.version_mismatch = [{"table": None, "stages": []}]
        self.assertIs(CF._skipped_record(ar, F, "a")["version_mismatch"], False)

    def test_ar_evidence_add_never_raises(self):
        class Ref:
            pass
        ref = Ref()
        setattr(ref, L.AR_TAP, ("proj", object()))
        ev = CS.ArEvidence()
        ev.add("c", 0, 0, "out", object(), ref)                 # not a tensor: counted, not raised
        self.assertEqual(ev.per["proj"]["errors"], 1)
        self.assertEqual(ev.per["proj"]["cases"], 0)
        rec = ev.record({"stages": [{"id": "proj", "tp": 2, "allreduce": {"round": "trunc"}}]})
        self.assertEqual(rec["proj"]["decision"], "no_evidence")
        self.assertFalse(rec["proj"]["differs"])
        bad = Ref()
        setattr(bad, L.AR_TAP, 42)                               # not a (sid, total) pair: no stage known
        ev.add("c", 0, 0, "out", object(), bad)
        self.assertEqual(ev.errors, 1)


# ---------------------------------------------------------------------------
# torch
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAVE_TORCH, "torch")
class BiasControlTest(unittest.TestCase):
    """Cross-review: a reference biased in magnitude by about 0.2% (0.25-0.5 bf16 ulp) made the sign test pick the
    wrong rounding decisively (tmp/xreview/sim/ar_sim2.py). It must come out inconclusive; clean captures with
    zero-mean noise stay decisive and correct; heavy noise is inconclusive."""
    N = 4096 * 30

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.quiet = lambda m: None

    def tearDown(self):
        shutil.rmtree(self.root)

    @staticmethod
    def bf(x):
        return x.to(torch.float32).to(torch.bfloat16).to(torch.float64)

    def decide(self, cap, tot):
        a = L.ar_round_agreement(cap.to(torch.bfloat16), tot)
        return CS.ar_decide_record(a)

    def reviewer(self, truth, scale, p, seed=0):
        """ar_sim2.py: 4 bf16 partials summed in fp32 (the kernel), captured trunc / rne; the reference partials are
        the same bf16 values off by one partial ulp on a fraction ``p`` (zero-mean) and by ``scale`` relatively."""
        g = torch.Generator().manual_seed(seed)
        n = self.N
        kparts = [self.bf(torch.randn(n, generator=g, dtype=torch.float64) * 0.5) for _ in range(4)]
        rparts = []
        for q in kparts:
            u = (q.abs().log2().floor() - 7).exp2()
            flip = (torch.rand(n, generator=g) < p).double() * torch.sign(torch.randn(n, generator=g))
            rparts.append(q + flip * u + q * scale)
        ksum = sum(k.to(torch.float32) for k in kparts).to(torch.float64)
        cap = L._round_mode(ksum, "bf16", "trunc") if truth == "trunc" else self.bf(ksum)
        return self.decide(cap, sum(rparts))

    def test_reviewer_scenarios_are_inconclusive(self):
        for p in (0.0, 0.3):
            d = self.reviewer("trunc", -2e-3, p)           # trunc capture, reference 0.2% smaller: said rne before
            self.assertEqual((d["decision"], d["decision_reason"]), ("inconclusive", "bias-confounded"), (p, d))
            d = self.reviewer("rne", 2e-3, p)              # rne capture, reference 0.2% larger: said trunc before
            self.assertEqual((d["decision"], d["decision_reason"]), ("inconclusive", "bias-confounded"), (p, d))
            for truth in ("trunc", "rne"):                 # every other bias of the simulation too
                for scale in (-4e-3, 2e-3 if truth == "trunc" else -2e-3, 4e-3):
                    self.assertEqual(self.reviewer(truth, scale, p)["decision"], "inconclusive", (truth, scale, p))

    def test_reviewer_unbiased_is_decisive(self):
        for p in (0.0, 0.3):                               # exact partial sums (many exactly representable, ties)
            for truth in ("trunc", "rne"):
                d = self.reviewer(truth, 0.0, p)
                self.assertEqual((d["decision"], d["decision_reason"]), (truth, "decisive"), (truth, p, d))
                self.assertLess(abs(d["implied_bias"][truth]), 0.05, d)

    def noisy(self, truth, sigma, seed=1):
        g = torch.Generator().manual_seed(seed)
        tot = torch.randn(self.N, generator=g, dtype=torch.float64)
        u = (tot.abs().log2().floor() - 7).exp2()
        ref = tot + sigma * u * torch.randn(self.N, generator=g, dtype=torch.float64)
        cap = L._round_mode(tot, "bf16", "trunc") if truth == "trunc" else self.bf(tot)
        return self.decide(cap, ref)

    def test_zero_mean_noise(self):
        for truth in ("trunc", "rne"):
            d = self.noisy(truth, 0.1)
            self.assertEqual((d["decision"], d["decision_reason"]), (truth, "decisive"), d)
            self.assertLess(abs(d["implied_bias"][truth]), 0.02, d)
            self.assertLess(abs(d["bias_spread"]), 0.02, d)
            d = self.noisy(truth, 3.0)                     # heavy noise
            self.assertEqual(d["decision"], "inconclusive", d)

    def test_agreement_bias_fields(self):
        tot = torch.tensor([1.0 + 2 ** -8, 1.0 + 3 * 2 ** -8, 1.0 + 2 ** -7 + 2 ** -9, -(1.0 + 2 ** -9), 1.0, 0.0,
                            float("inf")], dtype=torch.float64)            # bf16 ulp at 1.0: 2^-7
        cap = L._round_mode(tot, "bf16", "rne").to(torch.bfloat16)
        a = L.ar_round_agreement(cap, tot)
        # ties (1 + 2^-8: rne down; 1 + 3 * 2^-8: rne up), the exactly representable 1.0, zero and inf are left out
        self.assertEqual(a["bias_n"], 2)
        # 1 + 2^-7 + 2^-9 -> 1 + 2^-7 (-0.25 ulp); -(1 + 2^-9) -> -1 (-0.25 ulp, magnitude direction)
        self.assertAlmostEqual(a["bias_sum"], -0.5)
        self.assertEqual((a["bias_lo_n"], a["bias_hi_n"]), (2, 0))
        self.assertEqual(a["elements"], 7)
        self.assertEqual(a["bias_coarse"], 0)                              # no partials recorded: none left out
        self.assertAlmostEqual(a["bias_lo_mant_sum"], (1 + 2 ** -7) + 1.0)   # captured 1 + 2^-7 and -1
        self.assertEqual(a["bias_hi_mant_sum"], 0.0)
        # the same with the partials' magnitudes: element 2 as 1 + 2^-7 + 2^-9 == 2 - (1 - 2^-7 - 2^-9) cancels
        # below its largest partial's binade (ulp(2) > ulp(1)); element 3 has a partial of ulp >= half the output ulp
        big = torch.tensor([1.0, 1.0, 2.0, 1.0, 1.0, 0.0, 1.0], dtype=torch.float64)
        small = torch.tensor([2 ** -8, 2 ** -8, 1.0, 0.5, 1.0, math.inf, 1.0], dtype=torch.float64)
        a = L.ar_round_agreement(cap, tot, scale=(big, small))
        self.assertEqual((a["bias_n"], a["bias_coarse"], a["bias_sum"]), (0, 2, 0.0))
        self.assertEqual({k: a[k] for k in ("both", "trunc_only", "rne_only", "neither")},
                         {k: L.ar_round_agreement(cap, tot)[k] for k in ("both", "trunc_only", "rne_only", "neither")})

    def test_allreduce_records_the_partial_scale(self):
        """L.allreduce tags (max |partial|, min nonzero |partial|) (AR_SCALE); its sum is unchanged."""
        g = torch.Generator().manual_seed(4)
        parts = [torch.randn(3, 5, generator=g).to(torch.bfloat16) for _ in range(3)]
        parts[1][0, 0] = 0
        out = L.allreduce(parts)
        ref = parts[0].double().clone()
        for p in parts[1:]:
            ref += p.double()
        self.assertTrue(torch.equal(out, ref))
        big, small = getattr(out, L.AR_SCALE)
        a = torch.stack([p.double().abs() for p in parts])
        self.assertTrue(torch.equal(big, a.max(0).values))
        self.assertTrue(torch.equal(small, torch.where(a > 0, a, torch.full_like(a, math.inf)).min(0).values))
        out = L.allreduce([p.double() * 1.001 for p in parts], partial_fmt="bf16")   # the rounded partials
        self.assertTrue(torch.equal(getattr(out, L.AR_SCALE)[0],
                                    torch.stack([self.bf(p.double() * 1.001).abs() for p in parts]).max(0).values))

    def partial_noise(self, truth, tp, sigma, seed=0, lib=True, scale=0.0):
        """bf16 partials summed in fp32 (the kernel), captured ``truth``; the reference partials carry continuous
        zero-mean noise of ``sigma`` partial ulps (and a relative ``scale``), summed by L.allreduce (``lib``,
        which records the partials' magnitudes) or plainly."""
        g = torch.Generator().manual_seed(seed)
        kp = [self.bf(torch.randn(self.N, generator=g, dtype=torch.float64)) for _ in range(tp)]
        rp = [k * (1 + scale) + sigma * (k.abs().log2().floor() - 7).exp2()
              * torch.randn(self.N, generator=g, dtype=torch.float64) for k in kp]
        ks = sum(k.to(torch.float32) for k in kp).to(torch.float64)
        cap = L._round_mode(ks, "bf16", "trunc") if truth == "trunc" else self.bf(ks)
        return self.decide(cap, L.allreduce(rp) if lib else sum(rp))

    def test_continuous_partial_noise_stays_decisive(self):
        """Round-2 review (MEDIUM): continuous zero-mean noise on the reference partials made a correct sign test
        bias-confounded (exact sums no longer recognisable, cancelling sums, sign(total) correlated with the
        noise). With the partials' magnitudes (L.allreduce) it stays decisive and correct at TP 2 / 4."""
        for tp in (2, 4):
            for sigma in (0.05, 0.2):
                for truth in ("trunc", "rne"):
                    d = self.partial_noise(truth, tp, sigma)
                    self.assertEqual((d["decision"], d["decision_reason"]), (truth, "decisive"), (tp, sigma, d))
                    self.assertLess(abs(d["implied_bias"][truth]), 0.1, (tp, sigma, d))
        # without the partials' magnitudes (a plain total): the TP 2 trunc case still fails safe, never wrong
        d = self.partial_noise("trunc", 2, 0.05, lib=False)
        self.assertEqual((d["sign_test"], d["decision"]), ("trunc", "inconclusive"), d)

    def test_relative_bias_with_partial_noise_stays_inconclusive(self):
        for tp in (2, 4):
            for truth, scale in (("trunc", -2e-3), ("rne", 2e-3), ("trunc", 2e-3), ("rne", -2e-3)):
                d = self.partial_noise(truth, tp, 0.05, scale=scale)
                self.assertEqual(d["decision"], "inconclusive", (tp, truth, scale, d))

    def test_narrow_mantissa_band_is_no_bias_estimate(self):
        """Round-2 review (LOW): captured values with mantissa in [1.45, 1.55) and a reference 0.26% smaller
        (trunc capture): the halves barely differ, the spread cannot see the relative bias."""
        g = torch.Generator().manual_seed(5)
        m = 1.45 + 0.1 * torch.rand(self.N, generator=g, dtype=torch.float64)
        e = torch.randint(-3, 3, (self.N,), generator=g).double().exp2()
        x = torch.sign(torch.randn(self.N, generator=g, dtype=torch.float64)) * m * e
        cap = L._round_mode(x, "bf16", "trunc")
        for scale in (-2.6e-3, 0.0):
            d = self.decide(cap, x * (1 + scale))
            self.assertEqual((d["decision"], d["decision_reason"]), ("inconclusive", "no-bias-estimate"), d)
            self.assertLess(d["mant_sep"], CS.AR_BIAS_MANT_SEP)

    def test_check_refs_and_auto_fit_keep_the_current_value(self):
        for capture, bias, current in (("trunc", 2e-3, "trunc"), ("rne", -2e-3, "rne")):
            root = os.path.join(self.root, capture)
            task, c = make_fixture(root, capture=capture, bias=bias, current=current)
            write_refs(c, literal=current)
            r = CS.cmd_check_refs(task, c)
            self.assertTrue(r["ok"], r["problems"])
            e = r["ar_evidence"]["proj"]
            self.assertEqual((e["decision"], e["decision_reason"], e["differs"]),
                             ("inconclusive", "bias-confounded", False), e)
            self.assertNotEqual(e["sign_test"], current, e)             # the sign test alone named the other one
            self.assertIn("implied_bias", e)
            sj = read(os.path.join(c, "stages.json"))
            with mock.patch.object(CF.Fitter, "evaluate", side_effect=AssertionError("evaluated")):
                f = CF.fit_params(task, c, log=self.quiet)
            self.assertEqual(f["stages"]["proj"]["status"], "skipped_refs_pass")
            self.assertEqual(read(os.path.join(c, "stages.json")), sj)
            f = CF.fit_params(task, c, log=self.quiet, mode="all", dry_run=True)   # --all: inconclusive, kept
            rec = f["stages"]["proj"]
            self.assertEqual(rec["ar_evidence"]["decision"], "inconclusive", rec["ar_evidence"])
            self.assertEqual(rec["ar_evidence"]["decision_reason"], "bias-confounded")
            self.assertEqual((rec["status"], rec["not_observable"]), ("not_observable", [AR]), rec)
            self.assertTrue(rec["ar_evidence"]["used"].startswith("inconclusive: the current value"), rec)
            self.assertEqual(read(os.path.join(c, "stages.json")), sj)

    def test_clean_fixture_stays_decisive(self):
        for capture in ("trunc", "rne"):
            task, c = make_fixture(os.path.join(self.root, capture), capture=capture)
            write_refs(c)
            e = CS.cmd_check_refs(task, c, write=False)["ar_evidence"]["proj"]
            self.assertEqual((e["decision"], e["decision_reason"]), (capture, "decisive"), e)


@unittest.skipUnless(HAVE_TORCH, "torch")
class BindingTest(unittest.TestCase):
    """round_to of an L.allreduce result reads stages.json; with the literal equal to stages.json the bytes and the
    check-refs numbers are those of the literal."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        L.reset_template_reads()
        L.reset_ar_notes()

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_binding_and_tap(self):
        g = {"_STAGES": StageLookupTest.DOC, "L": L}
        exec("def attn(parts, lit):\n    return L.round_to(L.allreduce(parts), 'bf16', lit)\n"
             "def other(parts, lit):\n    return L.round_to(L.allreduce(parts), 'bf16', lit)\n", g)
        gen = torch.Generator().manual_seed(1)
        parts = [torch.randn(64, 64, generator=gen, dtype=torch.float64) for _ in range(4)]
        total = sum(parts)
        lit_t = L._round_mode(total, "bf16", "trunc")
        lit_r = L._round_mode(total, "bf16", "rne")
        self.assertFalse(torch.equal(lit_t, lit_r))
        y = g["attn"](parts, "trunc")
        self.assertTrue(torch.equal(y, lit_t))                       # literal == stages.json: the same bytes
        self.assertEqual(getattr(y, L.AR_TAP)[0], "attn")
        self.assertIn(("attn", AR), L.template_reads())
        self.assertEqual(L.ar_notes(), {"literal_differs": {}, "unresolved": 0})
        y = g["attn"](parts, "rne")                                  # stages.json wins over the literal
        self.assertTrue(torch.equal(y, lit_t))
        self.assertEqual(L.ar_notes()["literal_differs"], {"attn": ("rne", "trunc")})
        y = g["other"](parts, "rne")                                 # no stage: the literal, no tap
        self.assertTrue(torch.equal(y, lit_r))
        self.assertIsNone(getattr(y, L.AR_TAP, None))
        self.assertEqual(L.ar_notes()["unresolved"], 1)
        # not the all-reduce result itself (a new tensor), or not bf16: unbound
        self.assertTrue(torch.equal(L.round_to(L.allreduce(parts) + 0, "bf16", "rne"), lit_r))
        self.assertTrue(torch.equal(L.round_to(L.allreduce(parts), "fp32", "rne"),
                                    total.to(torch.float32).to(torch.float64)))
        a = L.ar_round_agreement(lit_r.to(torch.bfloat16), total)
        self.assertEqual(a["trunc_only"], 0)
        self.assertEqual(a["neither"], 0)
        self.assertGreater(a["rne_only"], 1000)
        self.assertEqual(a["elements"], a["both"] + a["rne_only"])
        self.assertIsNone(L.ar_round_agreement(lit_r.to(torch.float32), total))      # not stored bf16

    def test_check_refs_numbers_identical_to_the_literal(self):
        """An existing Contract (literal == stages.json): check-refs' numbers equal those of the same reference with
        the binding defeated (``L.allreduce(parts) + 0`` is a new, unmarked tensor: the literal is used)."""
        task, c = make_fixture(self.root, capture="trunc")
        write_refs(c, literal="trunc")
        bound = CS.cmd_check_refs(task, c, write=False)
        self.assertTrue(bound["ok"], bound["problems"])
        write_refs(c, literal="trunc", ar_expr="(L.allreduce(parts) + 0)")
        plain = CS.cmd_check_refs(task, c, write=False)
        self.assertTrue(plain["ok"], plain["problems"])
        for k in ("max_err", "cases", "worst", "failures"):
            self.assertEqual(bound["checks"]["proj"][k], plain["checks"]["proj"][k], k)
        self.assertEqual(bound["layer"]["max_err"], plain["layer"]["max_err"])
        self.assertEqual(bound["warnings"], plain["warnings"])
        # the record: evidence only where the output is the bound all-reduce result
        self.assertEqual(bound["ar_evidence"]["proj"]["decision"], "trunc")
        self.assertEqual(plain["ar_evidence"]["proj"]["decision"], "no_evidence")

    def test_a_literal_that_differs_is_a_warning_and_stages_json_is_used(self):
        task, c = make_fixture(self.root, capture="trunc")
        write_refs(c, literal="rne")
        r = CS.cmd_check_refs(task, c, write=False)
        write_refs(c, literal="trunc")
        r2 = CS.cmd_check_refs(task, c, write=False)
        self.assertEqual(r["checks"]["proj"]["max_err"], r2["checks"]["proj"]["max_err"])
        w = [x for x in r["warnings"] if "literal 'rne'" in x]
        self.assertEqual(len(w), 1, r["warnings"])
        self.assertIn("allreduce.round is 'trunc'", w[0])
        self.assertTrue(r["ok"])

    def test_runner_context_binds_an_inline_all_reduce(self):
        task, c = make_fixture(self.root, capture="rne", noise=0.0)
        write_stages(c, current="rne")
        write_refs(c, literal="trunc", check_body=INLINE)
        r = CS.cmd_check_refs(task, c, write=False)
        self.assertEqual(r["checks"]["proj"]["max_err"], 0.0)       # bound to stages.json rne: bit-exact
        self.assertEqual(r["ar_evidence"]["proj"]["decision"], "rne")
        self.assertTrue(any("literal 'trunc'" in x for x in r["warnings"]))

    def test_negative_controls_downstream_stage_and_in_place(self):
        """Review: the binding stops at the all-reduce stage's own output. (a) a draft-style ``o_proj_ar`` returning
        the unrounded sum, rounded by the downstream ``post_norm`` stage, under LAYER's context with ONE all-reduce
        stage; (b) the all-reduce result changed in place (``h += resid``; ``h.add_``) before the round. Both keep
        the literal bytes, carry no tap and note no literal difference."""
        doc = {"stages": [{"id": "o_proj_ar", "tp": 4, "allreduce": {"round": "trunc"}}, {"id": "post_norm"}]}
        g = {"_STAGES": doc, "L": L}
        exec("def o_proj_ar(parts):\n    return L.allreduce(parts)\n"
             "def post_norm(x):\n    return L.round_to(x, 'bf16')\n"
             "def inplace(parts, resid):\n    h = L.allreduce(parts)\n    h += resid\n"
             "    return L.round_to(h, 'bf16', 'rne')\n"
             "def inplace_(parts, resid):\n    h = L.allreduce(parts)\n    h.add_(resid)\n"
             "    return L.round_to(h, 'bf16', 'rne')\n"
             "def plain(parts):\n    return L.round_to(L.allreduce(parts), 'bf16', 'rne')\n", g)
        gen = torch.Generator().manual_seed(3)
        parts = [torch.randn(64, 64, generator=gen, dtype=torch.float64) for _ in range(4)]
        resid = torch.randn(64, 64, generator=gen, dtype=torch.float64)
        total = sum(parts)
        rne, trunc = L._round_mode(total, "bf16", "rne"), L._round_mode(total, "bf16", "trunc")
        rne_r = L._round_mode(total + resid, "bf16", "rne")
        self.assertFalse(torch.equal(rne, trunc))
        with L.ar_context(doc):                                     # LAYER: exactly one all-reduce stage
            y = g["post_norm"](g["o_proj_ar"](parts))
            self.assertTrue(torch.equal(y, rne))                    # the literal (default rne), not trunc
            self.assertIsNone(getattr(y, L.AR_TAP, None))
            for fn in ("inplace", "inplace_"):
                y = g[fn](parts, resid)
                self.assertTrue(torch.equal(y, rne_r), fn)
                self.assertIsNone(getattr(y, L.AR_TAP, None), fn)
            self.assertEqual(L.ar_notes()["literal_differs"], {})
            # positive control: the unmodified result, inline under the same context, IS bound (trunc)
            y = g["plain"](parts)
            self.assertTrue(torch.equal(y, trunc))
            self.assertEqual(getattr(y, L.AR_TAP)[0], "o_proj_ar")
        # an inference-mode result has no version counter: it cannot be told apart and stays bound
        with torch.inference_mode(), L.ar_context(doc):
            y = g["plain"]([p.clone() for p in parts])
        self.assertTrue(torch.equal(y, trunc))


@unittest.skipUnless(HAVE_TORCH, "torch")
class CheckRefsEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_evidence_is_a_record_and_ranks_count_once(self):
        task, c = make_fixture(self.root, capture="rne")
        write_refs(c)
        r = CS.cmd_check_refs(task, c)
        self.assertTrue(r["ok"], r["problems"])                     # trunc passes the tol: evidence changes nothing
        e = r["ar_evidence"]["proj"]
        self.assertEqual(e["decision"], "rne")
        self.assertEqual((e["current"], e["differs"]), ("trunc", True))
        self.assertEqual(e["cases"], STEPS)                         # rank 1's identical capture counted once
        self.assertEqual(e["dup_cases"], STEPS)
        self.assertEqual(e["elements"], STEPS * T * H)
        self.assertEqual(e["checks"], ["proj"])
        self.assertEqual(e["discordant"], e["rne_only"] + e["trunc_only"])
        self.assertGreater(e["rne_only"], 5 * e["trunc_only"])
        on_disk = json.load(open(os.path.join(c, "ref_check.json")))
        self.assertEqual(on_disk["ar_evidence"]["proj"]["decision"], "rne")

    def test_no_all_reduce_stage_no_key(self):
        task, c = make_fixture(self.root, capture="rne")
        doc = json.load(open(os.path.join(c, "stages.json")))
        doc["stages"][0]["tp"] = 1
        CS._write_json(os.path.join(c, "stages.json"), doc)
        write_refs(c)
        r = CS.cmd_check_refs(task, c, write=False)
        self.assertNotIn("ar_evidence", r)

    def test_dedup_without_the_numpy_bridge(self):
        """Review: an image whose torch cannot hand bytes to numpy still dedups the ranks by content (torch.save)."""
        task, c = make_fixture(self.root, capture="rne")
        write_refs(c)
        with mock.patch.object(torch.Tensor, "numpy", side_effect=RuntimeError("Numpy is not available")):
            r = CS.cmd_check_refs(task, c, write=False)
        e = r["ar_evidence"]["proj"]
        self.assertEqual((e["cases"], e["dup_cases"], e["errors"]), (STEPS, STEPS, 0))
        self.assertEqual(e["decision"], "rne")

    def test_an_evidence_failure_never_changes_check_refs(self):
        task, c = make_fixture(self.root, capture="rne")
        write_refs(c)
        ref = CS.cmd_check_refs(task, c, write=False)
        with mock.patch.object(L, "ar_round_agreement", side_effect=ValueError("odd capture")):
            r = CS.cmd_check_refs(task, c, write=False)
        self.assertEqual(r["ok"], ref["ok"])
        for k in ("max_err", "cases", "worst", "failures", "errors"):
            self.assertEqual(r["checks"]["proj"][k], ref["checks"]["proj"][k], k)
        e = r["ar_evidence"]["proj"]
        self.assertEqual(e["errors"], STEPS * TP)
        self.assertEqual(e["decision"], "no_evidence")
        self.assertFalse(e["differs"])


@unittest.skipUnless(HAVE_TORCH, "torch")
class FitAllReduceTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.quiet = lambda m: None

    def tearDown(self):
        shutil.rmtree(self.root)

    def fit(self, task, c, **kw):
        kw.setdefault("mode", "all")
        return CF.fit_params(task, c, log=self.quiet, **kw)

    def test_rne_capture_selects_rne_and_writes_allreduce_fit(self):
        task, c = make_fixture(self.root, capture="rne")
        write_refs(c)
        draft = read(os.path.join(c, CS.DRAFT_STAGES))
        ref = read(os.path.join(c, "ref_stages.py"))
        r = self.fit(task, c)
        self.assertEqual(r["verdict"], "PASS", (r["problems"], r.get("check_refs_after")))
        rec = r["stages"]["proj"]
        self.assertEqual(rec["kind"], "allreduce")
        self.assertIsNone(rec["op"])
        self.assertEqual(rec["candidate_keys"], [AR])
        self.assertEqual(rec["bound_keys"], [AR])
        self.assertEqual(rec["status"], "changed")
        self.assertEqual(rec["changed"], {AR: {"from": "trunc", "to": "rne"}})
        self.assertEqual(rec["table"], {AR: "trunc"})
        self.assertEqual(rec["ar_table"]["table"], "vllm/tp_all_reduce")
        # both pass at the tol: the bit agreement decided, not max(err / tol)
        self.assertEqual(sorted(rec["ar_evidence"]["passing"]), ["rne", "trunc"])
        self.assertEqual(rec["ar_evidence"]["decision"], "rne")
        self.assertTrue(rec["ar_evidence"]["used"].startswith("decisive"))
        st = json.load(open(os.path.join(c, "stages.json")))["stages"][0]
        self.assertEqual(st["allreduce"]["round"], "rne")
        self.assertEqual(st["allreduce"]["fit"]["fields"], {AR: {"from": "trunc", "to": "rne"}})
        self.assertEqual(st["allreduce"]["fit"]["table"], "vllm/tp_all_reduce")
        self.assertNotIn("template", st)
        self.assertEqual(st["numerics"], {"out": {"tol": 0.02}})             # numerics never edited
        self.assertIn("fit-params: @allreduce.round 'trunc' -> 'rne'", st["note"])
        self.assertIn("knowledge table vllm/tp_all_reduce", st["note"])
        self.assertEqual(read(os.path.join(c, CS.DRAFT_STAGES)), draft)
        self.assertEqual(read(os.path.join(c, "ref_stages.py")), ref)
        d = json.load(open(os.path.join(c, CS.DELTA_FILE)))["deltas"]
        self.assertEqual([(x["table"], x["field"], x["table_value"], x["fitted_value"]) for x in d],
                         [("vllm/tp_all_reduce", AR, "trunc", "rne")])
        self.assertTrue(r["check_refs_after"]["ok"])
        chk = json.load(open(os.path.join(c, "ref_check.json")))
        self.assertEqual(chk["ar_evidence"]["proj"]["current"], "rne")
        self.assertFalse(chk["ar_evidence"]["proj"]["differs"])
        s = CS.fit_summary(c)
        self.assertEqual(s["stages"]["proj"], {"status": "changed", "changed": {AR: ["trunc", "rne"]}})
        self.assertTrue(s["consistent"])

    def test_both_roundings_pass_and_neither_is_bit_exact(self):
        """The case the discriminator exists for: max(err / tol) does not separate the two roundings here."""
        task, c = make_fixture(self.root, capture="rne")
        write_refs(c)
        with mock.patch.object(CF.Fitter, "_ar_pin", return_value=None):
            r = self.fit(task, c, dry_run=True)
        sel = r["stages"]["proj"]["candidates"]
        by = {x["op_params"][AR]: x for x in sel}
        self.assertTrue(by["rne"]["ok"] and by["trunc"]["ok"])
        self.assertFalse(by["rne"]["bit_exact"])                    # the model error hides the rounding

    def test_trunc_capture_is_confirmed_and_stages_json_byte_identical(self):
        task, c = make_fixture(self.root, capture="trunc")
        write_refs(c)
        sj = read(os.path.join(c, "stages.json"))
        r = self.fit(task, c)
        self.assertEqual(r["verdict"], "PASS", r["problems"])
        rec = r["stages"]["proj"]
        self.assertEqual(rec["status"], "confirmed")
        self.assertEqual(rec["selected"], {AR: "trunc"})
        self.assertEqual(rec["ar_evidence"]["decision"], "trunc")
        self.assertEqual(read(os.path.join(c, "stages.json")), sj)
        self.assertFalse(r["written"])
        self.assertEqual(json.load(open(os.path.join(c, CS.DELTA_FILE)))["deltas"], [])

    def test_large_noise_is_inconclusive_and_kept(self):
        task, c = make_fixture(self.root, capture="rne", noise=0.03, tol=0.3)
        write_refs(c)
        sj = read(os.path.join(c, "stages.json"))
        r = self.fit(task, c)
        rec = r["stages"]["proj"]
        self.assertEqual(rec["ar_evidence"]["decision"], "inconclusive", rec["ar_evidence"])
        self.assertEqual(rec["status"], "not_observable")
        self.assertEqual(rec["not_observable"], [AR])
        self.assertIn("inconclusive", rec["why"])
        self.assertEqual(read(os.path.join(c, "stages.json")), sj)
        self.assertEqual(r["verdict"], "PASS")

    def test_judged_with_the_same_tol_as_check_refs(self):
        task, c = make_fixture(self.root, capture="rne")
        write_refs(c)
        before = CS.cmd_check_refs(task, c, write=False)
        r = self.fit(task, c, dry_run=True)
        rec = r["stages"]["proj"]
        self.assertEqual(rec["checks"], ["proj"])
        self.assertEqual(rec["bounds"]["proj"], 0.02)
        base = next(x for x in rec["candidates"] if x["origin"] == "baseline")
        self.assertEqual(base["checks"]["proj"]["max_err"], before["checks"]["proj"]["max_err"])
        self.assertEqual(base["checks"]["proj"]["cases"], before["checks"]["proj"]["cases"])
        # a candidate outside the tol is out: trunc against a tol below its one-ulp error
        task2, c2 = make_fixture(os.path.join(self.root, "b"), capture="rne", noise=0.0, tol=1e-4)
        write_refs(c2)
        r2 = self.fit(task2, c2, dry_run=True)
        rec2 = r2["stages"]["proj"]
        by = {x["op_params"][AR]: x for x in rec2["candidates"]}
        self.assertFalse(by["trunc"]["ok"])
        self.assertTrue(by["rne"]["ok"])
        self.assertEqual(rec2["selected"], {AR: "rne"})
        self.assertTrue(rec2["ar_evidence"]["used"].startswith("no: only"))

    def test_auto_fits_the_ar_key_on_decisive_evidence_only(self):
        task, c = make_fixture(self.root, capture="rne")
        write_refs(c)
        self.assertTrue(CS.cmd_check_refs(task, c)["ok"])          # trunc passes: no covering check fails
        r = CF.fit_params(task, c, log=self.quiet)
        self.assertEqual(r["refs_check"]["failing_stages"], [])
        self.assertEqual(r["refs_check"]["ar_evidence"]["proj"]["decision"], "rne")
        rec = r["stages"]["proj"]
        self.assertEqual(rec["status"], "changed", rec)
        self.assertEqual(rec["only_keys"], [AR])
        self.assertIn("ar_evidence", rec["fitted_why"])
        self.assertEqual(json.load(open(os.path.join(c, "stages.json")))["stages"][0]["allreduce"]["round"], "rne")
        # review: the reference still says 'trunc', but allreduce.fit records the move: no warning afterwards
        after = CS.cmd_check_refs(task, c, write=False)
        self.assertTrue(after["ok"], after["problems"])
        self.assertFalse([x for x in after["warnings"] if "literal 'trunc'" in x], after["warnings"])
        self.assertEqual((after["ar_evidence"]["proj"]["current"], after["ar_evidence"]["proj"]["differs"]),
                         ("rne", False))
        write_stages(c, current="rne", draft=False)                 # the same value WITHOUT allreduce.fit: warned
        self.assertTrue([x for x in CS.cmd_check_refs(task, c, write=False)["warnings"] if "literal 'trunc'" in x])

    def test_auto_version_mismatch_alone_fits_nothing(self):
        task, c = make_fixture(self.root, capture="trunc")
        write_refs(c)
        rep = json.load(open(os.path.join(c, "draft_report.json")))
        rep["version_mismatch"] = [{"table": "vllm/tp_all_reduce", "stages": ["proj"], "fields": ["ar_round"]}]
        CS._write_json(os.path.join(c, "draft_report.json"), rep)
        CS.cmd_check_refs(task, c)
        sj = read(os.path.join(c, "stages.json"))
        with mock.patch.object(CF.Fitter, "evaluate", side_effect=AssertionError("evaluated")):
            r = CF.fit_params(task, c, log=self.quiet)
        rec = r["stages"]["proj"]
        self.assertEqual(rec["status"], "skipped_refs_pass")
        self.assertEqual(rec["kind"], "allreduce")
        self.assertEqual(rec["allreduce"], {"round": "trunc"})
        self.assertTrue(rec["version_mismatch"])
        self.assertEqual(read(os.path.join(c, "stages.json")), sj)
        w = [x for x in CS.fit_summary(c)["warnings"] if "not re-fitted" in x]
        self.assertEqual(len(w), 1)
        self.assertIn("vllm/tp_all_reduce", w[0])

    def test_auto_keeps_a_ref_check_without_ar_evidence(self):
        """Review: a ref_check.json written before W4.3 (no ``ar_evidence``) is current as before: no check-refs
        re-run (it may need a GPU group for checkpoint weights), no trigger; even a capture that would decide rne
        fits nothing."""
        task, c = make_fixture(self.root, capture="rne")
        write_refs(c)
        CS.cmd_check_refs(task, c)
        p = os.path.join(c, "ref_check.json")
        doc = json.load(open(p))
        self.assertEqual(doc["ar_evidence"]["proj"]["decision"], "rne")
        doc.pop("ar_evidence")
        CS._write_json(p, doc)
        sj = read(os.path.join(c, "stages.json"))
        with mock.patch.object(CS, "cmd_check_refs", wraps=CS.cmd_check_refs) as chk, \
                mock.patch.object(CF.Fitter, "evaluate", side_effect=AssertionError("evaluated")):
            r = CF.fit_params(task, c, log=self.quiet)
        self.assertEqual(chk.call_count, 0)
        self.assertNotIn("ran here", r["refs_check"]["source"])
        self.assertNotIn("ar_evidence", r["refs_check"])
        self.assertEqual(r["stages"]["proj"]["status"], "skipped_refs_pass")
        self.assertEqual(read(os.path.join(c, "stages.json")), sj)

    def test_a_template_stage_keeps_the_v2_targets(self):
        """A contract without all-reduce stages: the targets are the template stages only (nothing new)."""
        task, c = make_fixture(self.root, capture="trunc")
        doc = json.load(open(os.path.join(c, "stages.json")))
        doc["stages"][0]["tp"] = 1
        CS._write_json(os.path.join(c, "stages.json"), doc)
        write_refs(c)
        r = self.fit(task, c, dry_run=True)
        self.assertEqual(r["stages"], {})


@unittest.skipUnless(HAVE_TORCH, "torch")
class TemplateStagePinTest(unittest.TestCase):
    """Review: a TEMPLATE stage's ``@allreduce.round`` goes through ``Fitter._ar_pin`` too, next to another key
    (``gain``, read through ``_OP``; 2.0 fails every tol). Decisive -> rne ranked first and selected; inconclusive
    -> the current trunc pinned, the other key still chosen by RULE (confirmed, stages.json unchanged)."""

    AR_EXPR = 'L.allreduce([p * L.TemplateParams(_STAGES)("proj", "gain") for p in parts])'
    CANDS = {"gain": (1.0, 2.0), AR: ("rne", "trunc")}

    def setUp(self):
        self.root = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.root)

    def fixture(self, **kw):
        task, c = make_fixture(self.root, **kw)
        doc = json.load(open(os.path.join(c, "stages.json")))
        doc["stages"][0]["template"] = {"op": "linear", "backend": "vllm/fake", "op_params": {"gain": 1.0}}
        CS._write_json(os.path.join(c, "stages.json"), doc)
        CS._write_json(os.path.join(c, CS.DRAFT_STAGES), doc)
        write_refs(c, ar_expr=self.AR_EXPR)
        return task, c

    def fit(self, task, c):
        tinfo = {"backend": "vllm/fake", "commit": "1234567890", "rules": {}, "reasons": []}
        with mock.patch.object(CS, "template_candidates", return_value=self.CANDS), \
                mock.patch.object(CF, "_table", return_value=({"gain": 1.0}, tinfo)), \
                mock.patch.object(CF.Fitter, "_derives", return_value=(None, [])):
            return CF.fit_params(task, c, mode="all", log=lambda m: None)

    def test_decisive(self):
        task, c = self.fixture(capture="rne")
        r = self.fit(task, c)
        self.assertEqual(r["verdict"], "PASS", (r["problems"], r.get("check_refs_after")))
        rec = r["stages"]["proj"]
        self.assertNotIn("kind", rec)
        self.assertEqual(sorted(rec["bound_keys"]), sorted(["gain", AR]))
        self.assertEqual(rec["ar_evidence"]["decision"], "rne")
        self.assertTrue(rec["ar_evidence"]["used"].startswith("decisive"), rec["ar_evidence"]["used"])
        self.assertEqual(rec["selected"], {"gain": 1.0, AR: "rne"})
        self.assertEqual(rec["changed"], {AR: {"from": "trunc", "to": "rne"}})
        st = json.load(open(os.path.join(c, "stages.json")))["stages"][0]
        self.assertEqual(st["allreduce"], {"round": "rne"})            # the template record, not allreduce.fit
        self.assertEqual(st["template"]["fit"]["fields"], {AR: {"from": "trunc", "to": "rne"}})

    def test_inconclusive_pins_the_current_value(self):
        task, c = self.fixture(capture="rne", noise=0.03, tol=0.3)
        sj = read(os.path.join(c, "stages.json"))
        r = self.fit(task, c)
        rec = r["stages"]["proj"]
        self.assertEqual(rec["ar_evidence"]["decision"], "inconclusive", rec["ar_evidence"])
        self.assertEqual(rec["ar_evidence"]["used"], "inconclusive: the current value 'trunc' kept")
        self.assertEqual(rec["status"], "confirmed", rec.get("why"))
        self.assertEqual(rec["selected"], {"gain": 1.0, AR: "trunc"})
        self.assertNotIn(AR, rec["not_observable"])
        by = {(x["op_params"]["gain"], x["op_params"][AR]): x["ok"] for x in rec["candidates"]}
        self.assertTrue(by[(1.0, "rne")] and by[(1.0, "trunc")])     # both roundings pass: the pin decided
        self.assertFalse(by[(2.0, "trunc")])
        self.assertEqual(read(os.path.join(c, "stages.json")), sj)
        self.assertEqual(r["verdict"], "PASS")


@unittest.skipUnless(HAVE_TORCH, "torch")
class KnowledgeUntouchedTest(unittest.TestCase):
    """fit-params on an all-reduce stage in a subprocess WITHOUT PYTHONDONTWRITEBYTECODE: knowledge/ unchanged."""

    def test_knowledge_hashes_unchanged(self):
        root = tempfile.mkdtemp()
        try:
            task, c = make_fixture(root, capture="rne")
            write_refs(c)
            before = kn_hashes()
            env = {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}
            env["HIP_VISIBLE_DEVICES"] = ""
            p = subprocess.run([sys.executable, os.path.join(SCRIPTS, "contract_stage.py"), "fit-params",
                                "--task", task, "--contract", c, "--all"], env=env, capture_output=True, text=True,
                               timeout=600)
            self.assertIn("CONTRACT_FIT: PASS", p.stdout, p.stdout + p.stderr)
            self.assertEqual(kn_hashes(), before)
            self.assertEqual(json.load(open(os.path.join(c, "stages.json")))["stages"][0]["allreduce"]["round"], "rne")
        finally:
            shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
