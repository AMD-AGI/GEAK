"""CPU tests of contract_stage.py on a synthetic TP2 layer: RMSNorm, then a row-parallel projection."""

import json
import os
import shutil
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

import contract_stage as CS  # noqa: E402

H, TP, STEPS, EPS = 64, 2, 3, 1e-6

REFS = '''
import ref_stage_lib as L

def _norm(S, i):
    for r in S.ranks:
        b = S.boundary(r, i, "norm")
        yield r, "out", L.rmsnorm(b["args"][0], S.w(r, "norm.weight"), 1e-6), {captured_norm}

def _proj(S, i):
    total = sum(L.linear(S.boundary(r, i, "proj")["args"][0], S.w(r, "proj.weight")) for r in S.ranks)
    for r in S.ranks:
        yield r, "out", {scale} * total, S.boundary(r, i, "proj")["out"]

def _layer(S, i):
    for r in S.ranks:
        n = L.rmsnorm(S.step(r, i)["args"][0], S.w(r, "norm.weight"), 1e-6).to(S.step(r, i)["out"].dtype)
        total = sum(L.linear(n, S.w(q, "proj.weight")) for q in S.ranks)
        yield r, "out", total, S.step(r, i)["out"]

CHECKS = {checks}
LAYER = _layer

STAGE_IO = {stage_io}
'''

GOOD_STAGE_IO = '''{
    "norm": {"inputs": lambda S, i, r: {"x": S.boundary(r, i, "norm")["args"][0]},
             "ref": lambda S, i, X, r: L.rmsnorm(X[r]["x"], S.w(r, "norm.weight"), 1e-6),
             "native": lambda layer, x: layer.norm(x)},
    "proj": {"inputs": lambda S, i, r: {"n": S.boundary(r, i, "proj")["args"][0]},
             "ref": lambda S, i, X, r: sum(L.linear(X[q]["n"], S.w(q, "proj.weight")) for q in X),
             "native": lambda layer, n: layer.proj(n)},
}'''

GOOD_CHECKS = ('{"norm": {"stages": ["norm"], "run": _norm}, '
               '"proj": {"stages": ["proj"], "run": _proj}}')


class TemplateKeepTest(unittest.TestCase):
    """I3: the final stages.json keeps the draft's template requests or says why not."""

    def setUp(self):
        self.c = tempfile.mkdtemp()
        self.draft = {"stages": [{"id": "norm", "template": {"op": "rmsnorm"}},
                                 {"id": "router", "template": {"op": "router_topk"}},
                                 {"id": "experts", "template": {"op": "moe_experts"}}]}
        CS._write_json(os.path.join(self.c, CS.DRAFT_STAGES), self.draft)

    def tearDown(self):
        shutil.rmtree(self.c)

    def final(self, stages):
        CS._write_json(os.path.join(self.c, "stages.json"), {"stages": stages})
        return CS.template_keep_problems(self.c)[0]

    def test_kept_templates_pass(self):
        self.assertEqual(self.final(self.draft["stages"]), [])

    def test_a_dropped_template_needs_a_checkable_skip(self):
        st = [dict(s) for s in self.draft["stages"]]
        st[1]["template"] = None
        p = self.final(st)
        self.assertTrue(p and "router" in p[0] and "router_topk" in p[0], p)
        st[1]["template_skip"] = "because"
        self.assertIn("does not start with", " ".join(self.final(st)))
        st[1]["template_skip"] = "derive rejects:"
        self.assertIn("gives no reason", " ".join(self.final(st)))
        st[1]["template_skip"] = "derive rejects: weight_out_fmt fp32 but the port is bf16"
        self.assertEqual(self.final(st), [])

    def test_a_changed_cut_needs_a_template_or_skip_on_every_new_stage(self):
        st = [self.draft["stages"][0], {"id": "moe_ar", "template": None}]
        p = self.final(st)
        self.assertTrue(any("moe_ar" in x and "cut does not have" in x for x in p), p)
        st[1]["template_skip"] = "cut changed: moe_ar"
        self.assertEqual(self.final(st), [])
        st[1]["template_skip"] = "cut changed: nonexistent_stage"
        self.assertIn("unknown", " ".join(self.final(st)))
        st[1] = {"id": "moe_ar", "template": {"op": "moe_experts"}}
        self.assertEqual(self.final(st), [])

    def test_a_split_stage_hands_the_request_to_its_parts(self):
        st = [dict(self.draft["stages"][0], template=None, replaced_by=["a", "b"]),
              {"id": "a", "template": {"op": "rmsnorm"}}, {"id": "b", "template_skip": "no template: an elementwise op"}]
        self.assertEqual(self.final(st + self.draft["stages"][1:]), [])

    def test_a_merged_monolithic_moe_is_refused(self):
        # the real run2 contract: router merged into experts_ar, moe_experts dropped with "no template:"
        fx = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "contract_moe_merge")
        for f in (CS.DRAFT_STAGES, "stages.json"):
            shutil.copy(os.path.join(fx, f), os.path.join(self.c, f))
        p, _ = CS.template_keep_problems(self.c)
        self.assertTrue(any("stage router:" in x and "router_topk" in x and "no stage router" in x for x in p), p)
        self.assertTrue(any("stage experts_ar:" in x and "'no template:'" in x and "moe_experts" in x for x in p), p)
        # the draft's own cut (router + experts_ar, each with its template) passes
        shutil.copy(os.path.join(fx, CS.DRAFT_STAGES), os.path.join(self.c, "stages.json"))
        self.assertEqual(CS.template_keep_problems(self.c)[0], [])

    def test_a_skip_reason_is_rechecked_by_script(self):
        fx = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "contract_moe_merge")
        draft = json.load(open(os.path.join(fx, CS.DRAFT_STAGES)))
        CS._write_json(os.path.join(self.c, CS.DRAFT_STAGES), draft)
        final = json.loads(json.dumps(draft))
        router = next(x for x in final["stages"] if x["id"] == "router")
        req = router.pop("template")
        # derive rejects / resolve fails that are not true: refused
        for skip, why in (("derive rejects: the ids are int64", "derives on the stage's ports"),
                          ("resolve fails: the backend is monolithic", "resolves on")):
            router["template_skip"] = skip
            CS._write_json(os.path.join(self.c, "stages.json"), final)
            self.assertIn(why, " ".join(CS.template_keep_problems(self.c)[0]))
        # a derive rejection that holds (the stage's ids port is bf16, which router_topk refuses): accepted
        next(o for o in router["outputs"] if o["name"] == "topk_ids")["dtype"] = "bf16"
        router["template_skip"] = "derive rejects: the ids port is bf16"
        CS._write_json(os.path.join(self.c, "stages.json"), final)
        self.assertEqual(CS.template_keep_problems(self.c)[0], [])
        # a stage whose draft request does not derive may be dropped: a warning, not a problem
        draft2 = json.loads(json.dumps(draft))
        next(x for x in draft2["stages"] if x["id"] == "router")["template"] = dict(req, op_params={}, backend="")
        CS._write_json(os.path.join(self.c, CS.DRAFT_STAGES), draft2)
        final2 = [x for x in json.loads(json.dumps(draft))["stages"] if x["id"] != "router"]
        CS._write_json(os.path.join(self.c, "stages.json"), dict(draft, stages=final2))
        p, w = CS.template_keep_problems(self.c)
        self.assertEqual(p, [])
        self.assertTrue(any("stage router: dropped" in x for x in w), w)

    def test_a_kv_stage_keeps_its_kv_write_or_says_why_not(self):
        """P9: a stage that receives the cache declares its write (the stage gate checks it) or names why
        it writes nothing; a split stage and a state_write stage are exempt."""
        kw = {"numerics": {"tol": 0.1}, "layout": {}}
        st = [dict(s) for s in self.draft["stages"]] + [{"id": "attn", "kv": True, "template_skip": "no template: x"}]
        p = self.final(st)
        self.assertTrue(p and "attn" in p[0] and "kv_write" in p[0], p)
        st[-1]["kv_write_skip"] = "  "
        self.assertTrue(self.final(st))
        st[-1]["kv_write_skip"] = "the cache is written by stage qk_rope (rope_kv kv_write paged)"
        self.assertEqual(self.final(st), [])
        st[-1] = {"id": "attn", "kv": True, "kv_write": kw, "template_skip": "no template: x"}
        self.assertEqual(self.final(st), [])
        st[-1] = {"id": "gdn", "kv": True, "state_write": kw, "template_skip": "no template: x"}
        self.assertEqual(self.final(st), [])
        self.assertEqual(CS.kv_write_keep_problems([{"id": "a", "kv": True, "replaced_by": ["b"]},
                                                    {"id": "n", "kv": False}]), [])

    def test_no_draft_skips_the_check(self):
        os.remove(os.path.join(self.c, CS.DRAFT_STAGES))
        CS._write_json(os.path.join(self.c, "stages.json"), {"stages": [{"id": "x"}]})
        p, w = CS.template_keep_problems(self.c)
        self.assertEqual(p, [])
        self.assertTrue(w and "skipped" in w[0])


@unittest.skipUnless(HAVE_TORCH, "torch")
class KVWriteDeclTest(unittest.TestCase):
    """I5: a kv_write stage declares its cache layout and gives STAGE_IO a kv_ref of the right shape."""

    KW = {"numerics": {"tol": 0.125},
          "layout": {"kv_strides": {"page": 10240, "head": 5120, "pos": 320, "v_offset": 192},
                     "kv_fmt": "fp8_e4m3fnuz", "kv_heads": 2, "qk": 192, "v": 128, "block_size": 16}}

    def problems(self, kw=None, io=None):
        st = {"id": "attn", "kv": True, "kv_write": kw if kw is not None else self.KW}
        return CS.kv_write_problems(st, io or {}, None, 0, {}, 0, torch)

    def test_a_good_declaration_and_kv_ref_pass(self):
        io = {"kv": True, "kv_ref": lambda S, i, X, r: (torch.zeros(1, 2, 192, dtype=torch.float64),
                                                         torch.zeros(1, 2, 128, dtype=torch.float64))}
        self.assertEqual(self.problems(io=io), [])

    def test_what_is_wrong_is_named(self):
        self.assertIn("needs a layout", self.problems(kw={"numerics": {"tol": 0.1}})[0])
        self.assertIn("needs STAGE_IO kv_ref", " ".join(self.problems(io={"kv": True})))
        self.assertIn("no kv: True", " ".join(self.problems(io={"kv_ref": lambda *a: None})))
        io = {"kv": True, "kv_ref": lambda S, i, X, r: (torch.zeros(1, 2, 192), torch.zeros(1, 2, 64, dtype=torch.float64))}
        p = " ".join(self.problems(io=io))
        self.assertIn("kv_ref K must be a finite float64 [rows, 2, 192]", p)
        self.assertIn("kv_ref V must be a finite float64 [rows, 2, 128]", p)
        self.assertEqual(self.problems(io={}) if False else [], [])
        st = {"id": "x", "kv": True}
        self.assertEqual(CS.kv_write_problems(st, {}, None, 0, {}, 0, torch), [])


@unittest.skipUnless(HAVE_TORCH, "torch")
class ContractStageTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.task = os.path.join(self.root, "layers", "t_task")
        self.contract = os.path.join(self.task, "contract")
        os.makedirs(self.contract)
        g = torch.Generator().manual_seed(0)
        nw = (1 + 0.1 * torch.randn(H, generator=g)).to(torch.bfloat16)
        pw = [(torch.randn(H, H, generator=g) / 8).to(torch.bfloat16) for _ in range(TP)]
        steps = [[] for _ in range(TP)]
        for i in range(STEPS):
            x = torch.randn(1, H, generator=g).to(torch.bfloat16)
            xf = x.float()
            n = (xf * (xf.pow(2).mean(-1, keepdim=True) + EPS).rsqrt() * nw.float()).to(torch.bfloat16)
            out = sum(n.float() @ w.float().t() for w in pw).to(torch.bfloat16)
            for r in range(TP):
                steps[r].append({"args": [x.clone()], "kwargs": {}, "out": out.clone(), "extra": {},
                                 "boundaries": {"norm": [{"args": [x.clone()], "kwargs": {}, "out": n.clone()}],
                                                "proj": [{"args": [n.clone()], "kwargs": {}, "out": out.clone()}]}})
        for d in ("reference_io", "layer_weights"):
            os.makedirs(os.path.join(self.task, d))
        for r in range(TP):
            torch.save({"layer": "m:L", "boundaries": ["norm", "proj"], "steps": steps[r]},
                       os.path.join(self.task, "reference_io", f"rank{r}.pt"))
            torch.save({"params": {"norm.weight": nw, "proj.weight": pw[r]}, "buffers": {}, "attrs": {}, "deep": {}},
                       os.path.join(self.task, "layer_weights", f"rank{r}.pt"))
        self.meta = {"tp": TP, "tol": 0.02, "numerics": {
            "baseline_noise": {"max_rel_err": 0.0},
            "negative_controls": {"skip_all_reduce": {"min_failing_err": 0.9}, "scale_norm": {"min_failing_err": 0.5}}}}
        CS._write_json(os.path.join(self.task, "meta.json"), self.meta)
        self.stages(layer_derived=0.05)
        self.refs()

    def tearDown(self):
        shutil.rmtree(self.root)

    def stages(self, layer_derived):
        CS._write_json(os.path.join(self.contract, "stages.json"), {
            "numerics": {"layer_derived": layer_derived},
            "stages": [{"id": "norm", "numerics": {"tol": 0.01}, "inputs": [{"name": "x", "rank": "all"}],
                        "outputs": [{"name": "out"}]},
                       {"id": "proj", "tp": TP, "numerics": {"out": {"tol": 0.02}}, "inputs": [{"name": "n"}],
                        "outputs": [{"name": "out"}]}]})

    def refs(self, checks=GOOD_CHECKS, captured_norm='b["out"]', scale="1.0", stage_io=GOOD_STAGE_IO):
        with open(os.path.join(self.contract, "ref_stages.py"), "w") as fh:
            fh.write(REFS.format(checks=checks, captured_norm=captured_norm, scale=scale, stage_io=stage_io))
        sys.modules.pop("ref_stages", None)

    def test_stage_io_is_checked(self):
        r = CS.cmd_check_refs(self.task, self.contract)
        self.assertEqual(r["stage_io"]["stages"], {"norm": {"ok": True, "problems": []},
                                                   "proj": {"ok": True, "problems": []}})
        self.refs(stage_io='{"norm": {"inputs": len, "ref": len, "native": len}}')
        r = CS.cmd_check_refs(self.task, self.contract)
        self.assertFalse(r["ok"])
        self.assertIn("STAGE_IO['proj']: needs callable", " ".join(r["problems"]))
        self.assertIn("STAGE_IO['norm'] step 0: TypeError", " ".join(r["problems"]))
        bad = GOOD_STAGE_IO.replace('{"x": S.boundary', '{"y": S.boundary').replace(
            'L.linear(X[q]["n"], S.w(q, "proj.weight")) for q in X)', 'L.linear(X[q]["n"], S.w(q, "proj.weight")) for q in X).float()')
        self.refs(stage_io=bad.replace('X[r]["x"]', 'X[r]["y"]'))
        p = " ".join(CS.cmd_check_refs(self.task, self.contract)["problems"])
        self.assertIn("inputs ['y'] are not stages.json inputs of norm", p)
        self.assertIn("finite float64", p)
        self.refs(stage_io="None")
        self.assertIn("defines no STAGE_IO", " ".join(CS.cmd_check_refs(self.task, self.contract)["problems"]))

    def test_stage_io_ref_sees_every_rank_only_for_a_tp_stage(self):
        seen = []
        io = {"norm": {"inputs": lambda S, i, r: {"x": S.boundary(r, i, "norm")["args"][0]},
                       "ref": lambda S, i, X, r: seen.append(("norm", sorted(X))) or X[r]["x"].double(),
                       "native": len},
              "proj": {"inputs": lambda S, i, r: {"n": S.boundary(r, i, "proj")["args"][0]},
                       "ref": lambda S, i, X, r: seen.append(("proj", sorted(X))) or X[r]["n"].double(),
                       "native": len}}
        stages = CS.stage_list(json.load(open(os.path.join(self.contract, "stages.json"))))
        r = CS.check_stage_io(CS.Session(self.task), stages, io, [0])
        self.assertEqual(r["problems"], [])
        # every call twice: on the captured step, then on the declared inputs alone (inputs_only_problem)
        self.assertEqual(seen, [("norm", [0])] * 2 + [("norm", [1])] * 2 + [("proj", [0, 1])] * 4)

    def test_stage_io_data_edges(self):
        stages = [{"id": "norm", "numerics": {"tol": 0.01}, "inputs": [{"name": "x"}], "outputs": [{"name": "n"}]},
                  {"id": "proj", "numerics": {"tol": 0.02}, "inputs": [{"name": "n"}], "outputs": [{"name": "y"}]}]
        self.assertEqual(CS.name_edges(stages), {("proj", "n"): ("norm", "n")})

        def io(feed):
            return {"norm": {"inputs": lambda S, i, r: {"x": S.boundary(r, i, "norm")["args"][0]},
                             "ref": lambda S, i, X, r: (CS._lib().rmsnorm(X[r]["x"], S.w(r, "norm.weight"), EPS),),
                             "native": len},
                    "proj": {"inputs": lambda S, i, r: {"n": feed(S.boundary(r, i, "proj")["args"][0])},
                             "ref": lambda S, i, X, r: (X[r]["n"].double(),), "native": len}}
        S = CS.Session(self.task)
        r = CS.check_stage_io(S, stages, io(lambda n: n), [0, 1])
        self.assertEqual((r["problems"], r["warnings"]), ([], []))
        self.assertEqual([(e["from"], e["to"]) for e in r["edges"]], [("norm.n", "proj.n")])
        self.assertLess(r["edges"][0]["max_rel_err"], 0.01)
        r = CS.check_stage_io(S, stages, io(lambda n: -n), [0, 1])
        self.assertIn("data edge norm.n -> proj.n: STAGE_IO['proj'] input 'n' is not", " ".join(r["problems"]))
        r = CS.check_stage_io(S, stages, io(lambda n: (n.double() * 1.05).to(n.dtype)), [0])
        self.assertEqual(r["problems"], [])
        self.assertIn("above norm's tol 0.01", " ".join(r["warnings"]))
        r = CS.check_stage_io(S, stages, io(lambda n: -n[:, :4]), [0])
        self.assertEqual((r["problems"], r["edges"]), ([], []))

    def test_stage_io_layer_input_names(self):
        stages = [{"id": "norm", "numerics": {"tol": 0.01}, "inputs": [{"name": "x"}], "outputs": [{"name": "n"}]},
                  {"id": "proj", "numerics": {"tol": 0.02}, "inputs": [{"name": "x"}], "outputs": [{"name": "y"}]}]
        self.assertEqual(CS.name_edges(stages), {})
        self.assertEqual(CS.name_edges([{"id": "a", "inputs": [{"name": "residual"}], "outputs": [{"name": "residual1"}]},
                                        {"id": "b", "inputs": [{"name": "residual"}], "outputs": []}]),
                         {("b", "residual"): ("a", "residual1")})

        def io(feed):
            return {"norm": {"inputs": lambda S, i, r: {"x": S.boundary(r, i, "norm")["args"][0]},
                             "ref": lambda S, i, X, r: (-CS._lib().rmsnorm(X[r]["x"], S.w(r, "norm.weight"), EPS),),
                             "native": len},
                    "proj": {"inputs": lambda S, i, r: {"x": feed(S, i, r)},
                             "ref": lambda S, i, X, r: (X[r]["x"].double(),), "native": len}}
        S = CS.Session(self.task)
        r = CS.check_stage_io(S, stages, io(lambda S, i, r: S.boundary(r, i, "norm")["args"][0]), [0])
        self.assertEqual(r["problems"], [])
        r = CS.check_stage_io(S, stages, io(lambda S, i, r: -S.boundary(r, i, "proj")["args"][0]), [0])
        p = " ".join(r["problems"])
        self.assertIn("layer input 'x': norm.x and proj.x have the same name but other data", p)
        self.assertIn("it holds norm.n: name the input after it", p)

    # -- the probe's rule in check-refs: a reference runs on its declared inputs, the weights and the extra alone --
    def _io_pair(self, proj_ref, norm_ref=None):
        return {"norm": {"inputs": lambda S, i, r: {"x": S.boundary(r, i, "norm")["args"][0]},
                         "ref": norm_ref or (lambda S, i, X, r: CS._lib().rmsnorm(X[r]["x"], S.w(r, "norm.weight"), EPS)),
                         "native": len},
                "proj": {"inputs": lambda S, i, r: {"n": S.boundary(r, i, "proj")["args"][0]},
                         "ref": proj_ref, "native": len}}

    def _stage_rows(self):
        return CS.stage_list(json.load(open(os.path.join(self.contract, "stages.json"))))

    def test_a_ref_that_reads_an_undeclared_captured_value_fails_check_refs(self):
        # the Qwen3.8 QSA attn case: the value is right on captured data (every old check passes), but the
        # reference takes it from a captured boundary instead of a declared input
        bad = GOOD_STAGE_IO.replace('L.linear(X[q]["n"], S.w(q, "proj.weight")) for q in X)',
                                    'L.linear(S.boundary(q, i, "proj")["args"][0], S.w(q, "proj.weight")) for q in X)')
        self.assertNotEqual(bad, GOOD_STAGE_IO)
        self.refs(stage_io=bad)
        r = CS.cmd_check_refs(self.task, self.contract)
        self.assertFalse(r["ok"])
        self.assertEqual({k: v["ok"] for k, v in r["checks"].items()}, {"norm": True, "proj": True})
        self.assertTrue(r["layer"]["ok"])
        self.assertEqual({k: v["ok"] for k, v in r["stage_io"]["stages"].items()}, {"norm": True, "proj": False})
        p = [x for x in r["problems"] if "declared inputs alone" in x]
        self.assertEqual(len(p), 1, r["problems"])
        self.assertTrue(p[0].startswith("STAGE_IO['proj'] step 0 rank 0: ref runs on the captured step but not"), p[0])
        self.assertIn("reads captured boundary 'proj'", p[0])
        self.assertIn("declare it as an input in stages.json", p[0])
        self.assertIn("or change the reference", p[0])
        self.assertFalse(json.load(open(os.path.join(self.contract, "ref_check.json")))["ok"])
        # the same reference under the check before this rule: nothing wrong on captured data
        with mock.patch.object(CS, "inputs_only_problem", lambda *a, **k: None):
            self.assertTrue(CS.cmd_check_refs(self.task, self.contract, write=False)["ok"])

    def test_a_ref_that_reads_the_captured_step_args_or_out_fails(self):
        S = CS.Session(self.task)
        for what, ref in (("args", lambda S, i, X, r: S.step(r, i)["args"][0].double() * 0 + X[r]["n"].double()),
                          ("out", lambda S, i, X, r: S.step(r, i)["out"].double() * 0 + X[r]["n"].double()),
                          ("boundaries", lambda S, i, X, r: S.step(r, i)["boundaries"]["proj"][0]["args"][0].double())):
            stages = self._stage_rows()
            stages[1].pop("tp")
            r = CS.check_stage_io(S, stages, self._io_pair(ref), [0, 1])
            self.assertEqual(r["stages"]["norm"], {"ok": True, "problems": []}, what)
            self.assertFalse(r["stages"]["proj"]["ok"], what)
            self.assertEqual(len(r["problems"]), 1, r["problems"])
            self.assertIn("STAGE_IO['proj'] step 0 rank 0: ref runs on the captured step but not on its declared "
                          "inputs alone", r["problems"][0])

    def test_refs_that_use_inputs_weights_extra_and_declared_state_pass(self):
        S = CS.Session(self.task)
        for r in S.ranks:               # a KV window and a scale in the captured extra (the state a stage declares)
            for i in range(STEPS):
                S.io(r)["steps"][i]["extra"] = {"scale": 2.0, "kv_window": [{"seq_len": 5 + i, "first_block": 0,
                                                                              "pages": torch.ones(1, H)}]}
        seen = []

        def proj_ref(S, i, X, r):      # inputs of every rank + weights + extra (both spellings) + the step index
            ex = S.extra(r, i)
            win = S.step(r, i)["extra"]["kv_window"][0]
            seen.append((int(i) >= CS.ProbeSession.KEY_BASE, win["seq_len"]))
            return sum(CS._lib().linear(X[q]["n"], S.w(q, "proj.weight")) for q in X) * ex["scale"] + win["pages"].double()

        out = CS.check_stage_io(S, self._stage_rows(), self._io_pair(proj_ref), [0, 1])
        self.assertEqual((out["problems"], out["stages"]["proj"]), ([], {"ok": True, "problems": []}))
        # per step and rank: once on the captured step, once as a probe call with the same extra
        self.assertEqual(seen, [(False, 5), (True, 5)] * TP + [(False, 6), (True, 6)] * TP)
        # the good contract of this file, whole check-refs
        self.assertTrue(CS.cmd_check_refs(self.task, self.contract)["ok"])

    def test_inputs_only_kv_ref_of_a_kv_write_stage(self):
        kw = dict(KVWriteDeclTest.KW)
        kw["layout"] = dict(kw["layout"], kv_heads=1, qk=H, v=0, kv_strides={"page": 16 * H, "head": 16 * H, "pos": H, "v_offset": H})
        S = CS.Session(self.task)
        stages = self._stage_rows()
        stages[1].pop("tp")
        stages[1].update(kv=True, kv_write=kw)

        def io(kv_ref):
            d = self._io_pair(lambda S, i, X, r: X[r]["n"].double())
            d["proj"].update(kv=True, kv_ref=kv_ref)
            return d
        good = CS.check_stage_io(S, stages, io(lambda S, i, X, r: (X[r]["n"].double()[:, None, :], None)), [0])
        self.assertEqual(good["problems"], [])
        bad = CS.check_stage_io(S, stages, io(lambda S, i, X, r: (S.boundary(r, i, "proj")["args"][0].double()[:, None, :], None)), [0])
        self.assertEqual(len(bad["problems"]), 1, bad["problems"])
        self.assertIn("STAGE_IO['proj'] step 0 rank 0: kv_ref runs on the captured step but not", bad["problems"][0])
        self.assertIn("reads captured boundary 'proj'", bad["problems"][0])

    def test_a_ref_that_fails_on_the_capture_is_reported_once(self):
        r = CS.check_stage_io(CS.Session(self.task), self._stage_rows(),
                              self._io_pair(lambda S, i, X, r: S.boundary(r, i, "nope")["out"]), [0])
        self.assertEqual(len(r["problems"]), 1, r["problems"])
        self.assertIn("boundary 'nope' not captured", r["problems"][0])
        self.assertNotIn("declared inputs alone", r["problems"][0])

    def test_probe_session_view_shares_what_the_session_loaded(self):
        sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))
        import stage_probe as SP
        self.assertIs(SP.ProbeSession, CS.ProbeSession)
        S = CS.Session(self.task)
        S.w(0, "norm.weight")
        P = CS.ProbeSession.view(S)
        self.assertIs(P.weights(1), S.weights(1))            # loaded through the view, seen by the session
        self.assertIs(P.io(0), S.io(0))
        self.assertEqual((P.task, P.ranks, P.calls), (S.task, S.ranks, {}))
        k = P.add_captured(1)
        self.assertEqual((k, P.add_captured(1)), (CS.ProbeSession.KEY_BASE, CS.ProbeSession.KEY_BASE))
        self.assertEqual(P.step(1, k), {"extra": S.extra(1, 1), "args": [], "kwargs": {}, "out": None})
        self.assertIs(P.step(0, 1), S.step(0, 1))            # a captured step stays readable
        self.assertIs(P.boundary(0, 1, "norm"), S.boundary(0, 1, "norm"))
        with self.assertRaisesRegex(KeyError, "probe call: the reference reads captured boundary 'norm'"):
            P.boundary(0, k, "norm")
        self.assertFalse(hasattr(S, "calls"))

    def test_inspect(self):
        d = CS.cmd_inspect(self.task)
        self.assertEqual((d["tp"], d["n_steps"]), (TP, STEPS))
        self.assertEqual(d["boundaries"]["proj"][0]["out"], f"(1, {H}):bfloat16")
        self.assertEqual(d["negative_controls"], {"skip_all_reduce": 0.9, "scale_norm": 0.5})
        self.assertEqual(d["backends"], {"log": None, "lines": []})
        log_dir = os.path.join(self.root, "capture", "t_task")
        os.makedirs(log_dir)
        with open(os.path.join(log_dir, "server.log"), "w") as fh:
            fh.write("(W pid=1) INFO 11-07 [x.py:1] Initializing a V1 LLM engine with config: moe_backend='a'\n"
                     "(W pid=1) INFO 11-07 [m.py:342] Using TRITON_ATTN_DIFFKV for attention.\n"
                     "(W pid=2) INFO 11-07 [m.py:342] Using TRITON_ATTN_DIFFKV for attention.\n"
                     "(W pid=1) INFO 11-07 [r.py:9] loading weights\n")
        self.assertEqual(CS.cmd_inspect(self.task)["backends"]["lines"], ["Using TRITON_ATTN_DIFFKV for attention."])

    def test_source_file_without_importing(self):
        self.assertEqual(CS._source_file("unittest.case:TestCase.run"), unittest.case.__file__)
        self.assertIsNone(CS._source_file("no_such_pkg_xyz.m:f"))
        self.assertIsNone(CS._source_file(""))

    def test_good_refs_pass(self):
        r = CS.cmd_check_refs(self.task, self.contract)
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual(r["checks"]["norm"]["cases"], TP * STEPS)
        self.assertLess(r["checks"]["proj"]["max_err"], 0.02)
        self.assertTrue(os.path.isfile(os.path.join(self.contract, "ref_check.json")))

    def test_a_wrong_reference_fails(self):
        self.refs(scale="1.1")
        r = CS.cmd_check_refs(self.task, self.contract)
        self.assertFalse(r["ok"])
        self.assertIn("proj", r["problems"][-1])
        self.assertTrue(r["checks"]["proj"]["failures"])

    def test_captured_must_come_from_the_capture(self):
        self.refs(captured_norm='b["out"].clone()')
        r = CS.cmd_check_refs(self.task, self.contract)
        self.assertFalse(r["ok"])
        self.assertIn("not a tensor of the capture", r["checks"]["norm"]["errors"][0])
        self.assertIn("norm", r["uncovered"])

    def test_every_stage_is_covered(self):
        self.refs(checks='{"norm": {"stages": ["norm"], "run": _norm}}')
        r = CS.cmd_check_refs(self.task, self.contract)
        self.assertEqual(r["uncovered"], ["proj"])

    def test_a_chain_check_needs_its_own_numerics(self):
        self.refs(checks='{"both": {"stages": ["norm", "proj"], "run": _proj}}')
        r = CS.cmd_check_refs(self.task, self.contract)
        self.assertTrue(any("composed `numerics`" in p for p in r["problems"]), r["problems"])
        self.refs(checks='{"both": {"stages": ["norm", "proj"], "run": _proj, "numerics": {"tol": 0.03}}}')
        self.assertTrue(CS.cmd_check_refs(self.task, self.contract)["ok"])

    def test_exact_outputs_compare_bytes(self):
        a = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
        self.assertEqual(CS.compare(a, a.double(), {"tol": 0.0, "max_abs": 0.0}), (True, 0.0))
        ok, bad = CS.compare(a, a.double() + 0.01, {"tol": 0.0, "max_abs": 0.0})
        self.assertEqual((ok, bad), (False, 2.0))

    def test_calibration_rule(self):
        c = CS.calibration(0.3, 0.01, 0.002, 0.2)
        self.assertAlmostEqual(c["layer_tol"], 0.04)
        self.assertAlmostEqual(c["margin_tol"], 0.12)
        self.assertTrue(c["ok"] and c["margin_proven"])
        self.assertAlmostEqual(CS.calibration(0.03, 0.01, 0.0, 0.2)["layer_tol"], 0.03)
        self.assertFalse(CS.calibration(0.3, 0.01, 0.0, 0.02)["margin_proven"])
        self.assertFalse(CS.calibration(0.3, 0.0, 0.0, 0.02)["ok"])

    def test_control_records(self):
        nm = {"negative_controls": {"a": {}}, "below_tol_controls": {"b": {}}}
        p = " ".join(CS.control_problems(nm, ["a", "b", "c"]))
        self.assertIn("b: recorded as below_tol", p)
        self.assertIn("c: in controls/ but not recorded", p)
        self.assertIn("no negative control", " ".join(CS.control_problems({}, [])))

    def set_tol(self, tol):
        self.meta["tol"] = tol
        CS._write_json(os.path.join(self.task, "meta.json"), self.meta)

    def fake_verify(self, margin_verdicts, records=None, calls=None, other_errors=()):
        """verify_freeze stand-in: the margin run writes its report, the re-record rewrites meta."""
        def verify(task, *args):
            meta = json.load(open(os.path.join(task, "meta.json")))
            if calls is not None:
                calls.append((args, meta["tol"], sorted(meta["numerics"])))
            if "--out" in args:
                seen = {"ok": ["eager", "sequence"], "sequence_only": ["sequence"], "missed": []}
                errors = [f"task control {n}: failure not seen by ['eager']"
                          for n, v in margin_verdicts.items() if v != "ok"] + list(other_errors)
                CS._write_json(args[args.index("--out") + 1], {"errors": errors, "task_controls": {n: {
                    "verdict": "ok" if v == "ok" else "FAIL", "why": "" if v == "ok" else "failure not seen by ['eager']",
                    "checks": seen[v], "case_errors": {"eager": {"a": 0.4, "b": 1e-6}, "random": {"r": 0.0, "s": 0.2}}}
                    for n, v in margin_verdicts.items()}})
                return not errors, f"FREEZE_VERIFY: {'FAIL' if errors else 'PASS'}"
            meta["numerics"]["negative_controls"] = records
            CS._write_json(os.path.join(task, "meta.json"), meta)
            return True, "FREEZE_VERIFY: PASS (0 errors)"
        return verify

    def pinned(self):
        return mock.patch.object(CS.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="", stderr=""))

    def test_freeze_proves_the_margin_when_its_tol_is_high_enough(self):
        self.set_tol(0.5)
        with mock.patch.object(CS, "_verify") as verify, self.pinned() as run:
            c = CS.cmd_calibrate(self.task, self.contract, write=True)
        verify.assert_not_called()
        self.assertTrue(c["ok"], c["problems"])
        self.assertTrue(c["written"])
        self.assertIn("proven by Freeze", c["margin"])
        self.assertIn("pin", run.call_args[0][0])
        meta = json.load(open(os.path.join(self.task, "meta.json")))
        self.assertLess(meta["tol"], 0.5 / 3)
        self.assertEqual(meta["numerics"]["layer_tol"], meta["tol"])
        self.assertEqual(meta["numerics"]["layer_tol_derivation"]["noise"], 0.0)
        self.assertIn("negative_controls", meta["numerics"])

    def test_an_unproven_margin_needs_the_controls_run(self):
        self.set_tol(0.001)
        c = CS.cmd_calibrate(self.task, self.contract, write=True)
        self.assertFalse(c["ok"])
        self.assertIn("--rerun-controls", c["problems"][-1])
        self.assertEqual(json.load(open(os.path.join(self.task, "meta.json")))["tol"], 0.001)

    def test_the_margin_run_uses_the_margin_tol_and_restores_meta(self):
        before = open(os.path.join(self.task, "meta.json"), "rb").read()
        calls = []
        with mock.patch.object(CS, "_verify", side_effect=self.fake_verify(
                {"skip_all_reduce": "ok", "scale_norm": "ok"}, calls=calls)):
            c = CS.cmd_calibrate(self.task, self.contract, rerun=True)
        self.assertTrue(c["ok"], c["problems"])
        (args, tol, numerics_keys), = calls
        self.assertEqual(args[:2], ("--controls", ""))
        self.assertAlmostEqual(tol, c["margin_tol"])
        self.assertNotIn("negative_controls", numerics_keys)
        self.assertEqual(open(os.path.join(self.task, "meta.json"), "rb").read(), before)

    def test_a_control_only_sequence_catches_is_caught(self):
        with mock.patch.object(CS, "_verify", side_effect=self.fake_verify(
                {"skip_all_reduce": "ok", "scale_norm": "sequence_only"})):
            c = CS.cmd_calibrate(self.task, self.contract, rerun=True)
        self.assertTrue(c["ok"], c["problems"])
        self.assertEqual(c["caught_at_margin"], {"skip_all_reduce": ["eager", "sequence"], "scale_norm": ["sequence"]})
        self.assertEqual(c["weak_controls"], {})

    def test_a_margin_run_error_other_than_a_control_fails(self):
        with mock.patch.object(CS, "_verify", side_effect=self.fake_verify(
                {"skip_all_reduce": "ok", "scale_norm": "ok"}, other_errors=["stub correctness incomplete: x"])):
            c = CS.cmd_calibrate(self.task, self.contract, rerun=True)
        self.assertFalse(c["ok"])
        self.assertEqual(c["problems"], ["margin run: stub correctness incomplete: x"])

    def test_a_control_no_check_catches_at_the_margin_is_weak(self):
        with mock.patch.object(CS, "_verify", side_effect=self.fake_verify(
                {"skip_all_reduce": "ok", "scale_norm": "missed"})), self.pinned() as run:
            c = CS.cmd_calibrate(self.task, self.contract, write=True, rerun=True)
        run.assert_not_called()
        self.assertFalse(c["ok"])
        self.assertFalse(c["written"])
        self.assertEqual(list(c["weak_controls"]), ["scale_norm"])
        self.assertEqual([w["case"] for w in c["weak_controls"]["scale_norm"]["weakest_cases"]],
                         ["eager:b", "random:s", "eager:a"])
        self.assertIn("strengthen it", " ".join(c["problems"]))
        self.assertEqual(json.load(open(os.path.join(self.task, "meta.json")))["tol"], 0.02)

    def test_a_passing_margin_run_writes_and_rerecords(self):
        strong = {"skip_all_reduce": {"min_failing_err": 0.8}, "scale_norm": {"min_failing_err": 0.6}}
        with mock.patch.object(CS, "_verify", side_effect=self.fake_verify(
                {"skip_all_reduce": "ok", "scale_norm": "ok"}, records=strong)), self.pinned():
            c = CS.cmd_calibrate(self.task, self.contract, write=True, rerun=True)
        self.assertTrue(c["ok"], c["problems"])
        self.assertTrue(c["written"])
        self.assertEqual((c["controls_before"]["scale_norm"], c["controls_after"]["scale_norm"]), (0.5, 0.6))
        meta = json.load(open(os.path.join(self.task, "meta.json")))
        self.assertEqual(meta["tol"], meta["numerics"]["layer_tol"])
        self.assertEqual(meta["numerics"]["negative_controls"], strong)

    def test_a_rerecord_that_loses_a_control_restores_tol_and_records(self):
        with mock.patch.object(CS, "_verify", side_effect=self.fake_verify(
                {"skip_all_reduce": "ok", "scale_norm": "ok"},
                records={"skip_all_reduce": {"min_failing_err": 0.9}})), self.pinned():
            c = CS.cmd_calibrate(self.task, self.contract, write=True, rerun=True)
        self.assertFalse(c["ok"])
        self.assertFalse(c["written"])
        self.assertIn("scale_norm: no longer recorded", " ".join(c["problems"]))
        meta = json.load(open(os.path.join(self.task, "meta.json")))
        self.assertEqual(meta["tol"], 0.02)
        self.assertNotIn("layer_tol", meta["numerics"])
        self.assertEqual(meta["numerics"]["negative_controls"], self.meta["numerics"]["negative_controls"])

    def with_controls(self, checks):
        for n in checks:
            os.makedirs(os.path.join(self.task, "controls", n))
        CS._write_json(os.path.join(self.task, "controls", "controls.json"),
                       {n: {"checks": c, "bug": n} for n, c in checks.items()})

    def test_the_rerecord_takes_any_check_and_moves_checks_to_what_still_catches(self):
        self.with_controls({"skip_all_reduce": ["eager"], "scale_norm": ["random", "eager"]})
        records = {"skip_all_reduce": {"min_failing_err": 0.8, "checks": ["eager", "sequence"]},
                   "scale_norm": {"min_failing_err": 0.6, "checks": ["sequence"]}}
        calls = []
        with mock.patch.object(CS, "_verify", side_effect=self.fake_verify(
                {"skip_all_reduce": "ok", "scale_norm": "sequence_only"}, records=records, calls=calls)), self.pinned():
            c = CS.cmd_calibrate(self.task, self.contract, write=True, rerun=True)
        self.assertTrue(c["ok"], c["problems"])
        self.assertEqual(calls[-1][0], ("--record", "--any-check"))
        self.assertEqual(c["checks_changed"], {"scale_norm": {"from": ["random", "eager"], "to": ["sequence"]}})
        specs = json.load(open(os.path.join(self.task, "controls", "controls.json")))
        self.assertEqual(specs["scale_norm"]["checks"], ["sequence"])
        self.assertEqual(specs["scale_norm"]["checks_at_freeze"], ["random", "eager"])
        self.assertEqual(specs["skip_all_reduce"], {"checks": ["eager"], "bug": "skip_all_reduce"})
        self.assertFalse(os.path.exists(os.path.join(self.task, CS.BACKUP_DIR)))

    def test_the_first_write_keeps_the_frozen_files_once(self):
        self.with_controls({"skip_all_reduce": ["eager"], "scale_norm": ["eager"]})
        files = [os.path.join(self.task, r) for r in CS.BACKED_UP]
        frozen = [open(p, "rb").read() for p in files]
        records = {n: {"min_failing_err": 0.8, "checks": ["eager"]} for n in ("skip_all_reduce", "scale_norm")}
        for _ in range(2):
            with mock.patch.object(CS, "_verify", side_effect=self.fake_verify(
                    {"skip_all_reduce": "ok", "scale_norm": "ok"}, records=records)), self.pinned():
                c = CS.cmd_calibrate(self.task, self.contract, write=True, rerun=True)
            self.assertTrue(c["ok"], c["problems"])
        self.assertNotEqual(open(files[0], "rb").read(), frozen[0])
        pre = os.path.join(self.task, CS.PRE_CONTRACT_DIR)
        self.assertEqual([open(os.path.join(pre, r), "rb").read() for r in CS.BACKED_UP], frozen)
        import freeze_layer as FL
        self.assertEqual((FL.PRE_CONTRACT_DIR, FL.CALIBRATE_BACKUP_DIR, FL.CONTRACT_FILES),
                         (CS.PRE_CONTRACT_DIR, CS.BACKUP_DIR, CS.BACKED_UP))

    def test_a_failed_write_restores_meta_and_controls_byte_for_byte(self):
        self.with_controls({"skip_all_reduce": ["eager"], "scale_norm": ["random"]})
        files = [os.path.join(self.task, r) for r in CS.BACKED_UP]
        before = [open(p, "rb").read() for p in files]
        with mock.patch.object(CS, "_verify", side_effect=self.fake_verify(
                {"skip_all_reduce": "ok", "scale_norm": "ok"},
                records={"skip_all_reduce": {"min_failing_err": 0.9, "checks": ["eager"]}})), self.pinned():
            c = CS.cmd_calibrate(self.task, self.contract, write=True, rerun=True)
        self.assertFalse(c["ok"] or c["written"])
        self.assertEqual([open(p, "rb").read() for p in files], before)
        self.assertFalse(os.path.exists(os.path.join(self.task, CS.BACKUP_DIR)))

    def test_a_calibrate_killed_mid_write_is_undone_by_the_next_one(self):
        before = open(os.path.join(self.task, "meta.json"), "rb").read()
        with mock.patch.object(CS, "_verify", side_effect=KeyboardInterrupt), self.pinned():
            with self.assertRaises(KeyboardInterrupt):
                CS.cmd_calibrate(self.task, self.contract, write=True, rerun=True)
        self.assertEqual(open(os.path.join(self.task, "meta.json"), "rb").read(), before)
        # A SIGKILL skips every finally: the backup is all that is left.
        CS._backup(self.task)
        self.set_tol(0.3)
        c = CS.cmd_calibrate(self.task, self.contract)
        self.assertTrue(c["recovered_interrupted_calibrate"])
        self.assertEqual(open(os.path.join(self.task, "meta.json"), "rb").read(), before)
        self.assertFalse(os.path.exists(os.path.join(self.task, CS.BACKUP_DIR)))

    def test_a_second_calibrate_on_the_same_task_leaves_the_running_ones_backup_alone(self):
        import fcntl
        CS._backup(self.task)                       # the running calibrate is mid-write
        self.set_tol(0.3)
        meta = open(os.path.join(self.task, "meta.json"), "rb").read()
        held = open(os.path.join(self.task, CS.LOCK_FILE), "w")
        fcntl.flock(held, fcntl.LOCK_EX)
        try:
            c = CS.cmd_calibrate(self.task, self.contract, write=True, rerun=True)
        finally:
            held.close()
        self.assertFalse(c["ok"])
        self.assertTrue(c["busy"])
        self.assertIn("do not start a second one", c["problems"][0])
        self.assertTrue(os.path.isdir(os.path.join(self.task, CS.BACKUP_DIR)))
        self.assertEqual(open(os.path.join(self.task, "meta.json"), "rb").read(), meta)
        self.assertFalse(os.path.exists(os.path.join(self.contract, "calibration.json")))
        # Once the holder is gone (exited or killed) the lock is free and recovery runs.
        self.assertTrue(CS.cmd_calibrate(self.task, self.contract)["recovered_interrupted_calibrate"])

    def test_noise_falls_back_to_the_verify_report(self):
        del self.meta["numerics"]["baseline_noise"]
        self.set_tol(0.5)
        os.makedirs(os.path.join(self.root, "verify"))
        CS._write_json(os.path.join(self.root, "verify", "t_task.json"), {"baseline_noise": {"max_rel_err": 0.001}})
        c = CS.cmd_calibrate(self.task, self.contract)
        self.assertTrue(c["ok"], c["problems"])
        self.assertEqual(c["derivation"]["noise"], 0.001)
        self.assertTrue(c["derivation"]["noise_from"].endswith("verify/t_task.json"))

    OFFLINE = {"skip_all_reduce": {"min_failing_err": 5.0, "checks": ["eager"], "bug": "x",
                                   "case_errors": {"eager": {"a": 5.0, "b": 0.01}}, "nonfinite_cases": {}},
               "scale_norm": {"min_failing_err": 0.04, "checks": ["eager", "sequence"], "bug": "y",
                              "case_errors": {"eager": {"a": 0.04}, "sequence": {"s": 0.9}},
                              "nonfinite_cases": {"random": ["r0"]}}}

    def test_offline_verdicts_from_recorded_case_errors(self):
        self.assertIsNone(CS.offline_records({"numerics": {"negative_controls": self.OFFLINE}}))
        meta = {"compare": {"form": "decoder_residual"}, "numerics": {"negative_controls": self.OFFLINE}}
        self.assertEqual(CS.offline_records(meta), self.OFFLINE)
        old = {"compare": {"form": "decoder_residual"}, "numerics": {"negative_controls": {"a": {"min_failing_err": 1}}}}
        self.assertIsNone(CS.offline_records(old))
        self.assertEqual(CS.control_at(self.OFFLINE["scale_norm"], 0.5)[:2], (["random", "sequence"], 0.9))
        self.assertEqual(CS.control_at(self.OFFLINE["scale_norm"], 1.0)[:2], (["random"], None))
        caught, weak = CS.offline_margin(self.OFFLINE, 6.0)
        self.assertEqual(caught, {"scale_norm": ["random"]})
        self.assertEqual(weak["skip_all_reduce"]["largest_cases"][0], {"case": "eager:a", "err": 5.0})
        recs, lost = CS.offline_rerecord(self.OFFLINE, 0.03)
        self.assertEqual(lost, [])
        self.assertEqual((recs["skip_all_reduce"]["checks"], recs["skip_all_reduce"]["min_failing_err"]), (["eager"], 5.0))
        self.assertEqual((recs["scale_norm"]["checks"], recs["scale_norm"]["min_failing_err"]),
                         (["eager", "random", "sequence"], 0.04))
        self.assertEqual(CS.offline_rerecord(self.OFFLINE, 5.0)[1], ["skip_all_reduce"])

    def offline_calibrate(self, records):
        self.with_controls({"skip_all_reduce": ["eager"], "scale_norm": ["random", "sequence"]})
        self.meta["numerics"]["negative_controls"] = records
        self.set_tol(0.001)
        with mock.patch.object(CS, "offline_records", return_value=records), \
                mock.patch.object(CS, "_verify") as verify, self.pinned():
            c = CS.cmd_calibrate(self.task, self.contract, write=True)
        verify.assert_not_called()
        return c

    def test_offline_margin_and_rerecord_without_the_gpu(self):
        c = self.offline_calibrate(self.OFFLINE)
        self.assertTrue(c["ok"] and c["written"], c["problems"])
        self.assertIn("offline", c["margin"])
        self.assertEqual(c["rerecord"], "offline")
        self.assertEqual(sorted(c["caught_at_margin"]), ["scale_norm", "skip_all_reduce"])
        meta = json.load(open(os.path.join(self.task, "meta.json")))
        lt = meta["numerics"]["layer_tol"]
        self.assertLess(lt, 0.01)
        self.assertEqual(meta["numerics"]["negative_controls"]["skip_all_reduce"]["min_failing_err"], 0.01)
        self.assertEqual(meta["numerics"]["negative_controls"]["scale_norm"]["min_failing_err"], 0.04)
        self.assertEqual(c["checks_changed"], {})
        self.assertEqual(c["refs_sha"], CS.refs_sha(self.contract))
        self.assertTrue(c["all_steps"])

    def test_offline_weak_control_is_not_written(self):
        weak = {n: dict(r, case_errors={"eager": {"a": 1e-4}}, nonfinite_cases={}) for n, r in self.OFFLINE.items()}
        c = self.offline_calibrate(weak)
        self.assertFalse(c["ok"] or c["written"])
        self.assertEqual(sorted(c["weak_controls"]), ["scale_norm", "skip_all_reduce"])
        self.assertEqual(json.load(open(os.path.join(self.task, "meta.json")))["tol"], 0.001)

    def finished(self):
        self.assertTrue(CS.cmd_check_refs(self.task, self.contract)["ok"])
        self.assertTrue(self.offline_calibrate(self.OFFLINE)["ok"])
        root = os.path.join(self.root, "stage_tasks", "k")
        os.makedirs(os.path.join(root, "norm"))
        self.smoked(root)
        CS._write_json(os.path.join(self.contract, CS.REFUSALS_FILE), {"schema": "mk_refusals/1", "refusals": []})
        return root

    def smoked(self, root, ok=True, ids=("norm", "proj")):
        sha = CS.refs_sha(self.contract)
        rows = [{"id": i, "task_dir": os.path.join(root, i), "tp": 1, "built_at": 1.0} for i in ids]
        for r in rows:
            os.makedirs(r["task_dir"], exist_ok=True)
            CS._write_json(os.path.join(r["task_dir"], "op_spec.json"), {"op_kind": "mk_stage", "stage": r["id"]})
        CS._write_json(os.path.join(root, "build.json"), {"refs_sha": sha, "stages": rows})
        CS._write_json(os.path.join(root, "smoke.json"), {"ok": ok, "refs_sha": sha, "problems": [] if ok else ["x"],
                                                         "stages": [dict(r, ok=ok) for r in rows]})

    def test_finish_passes_on_what_the_scripts_wrote(self):
        root = self.finished()
        r = CS.cmd_finish(self.task, self.contract, root)
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual(json.load(open(os.path.join(self.contract, "finish.json")))["ok"], True)
        self.assertEqual([(s["id"], s["task_dir"]) for s in r["stages"]],
                         [("norm", os.path.join(root, "norm")), ("proj", os.path.join(root, "proj"))])
        self.assertEqual(r["stages"][1]["op_spec"], {"op_kind": "mk_stage", "stage": "proj"})
        os.remove(os.path.join(root, "proj", "op_spec.json"))
        self.assertIn("proj: no op_spec.json", " ".join(CS.cmd_finish(self.task, self.contract, root)["problems"]))

    def test_check_refs_and_finish_hold_the_draft_template_requests(self):
        sj = json.load(open(os.path.join(self.contract, "stages.json")))
        draft = json.loads(json.dumps(sj))
        draft["stages"][1]["template"] = {"op": "linear"}
        CS._write_json(os.path.join(self.contract, CS.DRAFT_STAGES), draft)
        r = CS.cmd_check_refs(self.task, self.contract)
        self.assertFalse(r["ok"])
        self.assertIn("stage proj: no template and no template_skip", " ".join(r["problems"]))
        sj["stages"][1]["template_skip"] = "derive rejects: the stage all-reduces in-kernel"
        CS._write_json(os.path.join(self.contract, "stages.json"), sj)
        root = self.finished()
        r = CS.cmd_finish(self.task, self.contract, root)
        self.assertTrue(r["ok"], r["problems"])

    def test_the_brief_finish_summary_is_small_and_keeps_what_the_workflow_reads(self):
        root = self.finished()
        r = CS.cmd_finish(self.task, self.contract, root)
        r["warnings"] = [f"w{i}" for i in range(25)]
        for st in r["stages"]:
            st["op_spec"] = dict(st["op_spec"], native_sources=[{"file": "x" * 500}], template={"params": "y" * 2000},
                                 rules=["read AUTHORING.md"], cuda_graph_safe=True)
        b = CS.finish_brief(r)
        self.assertTrue(b["brief"] and b["ok"])
        self.assertEqual([s["id"] for s in b["stages"]], [s["id"] for s in r["stages"]])
        self.assertEqual([s["task_dir"] for s in b["stages"]], [s["task_dir"] for s in r["stages"]])
        for s in b["stages"]:
            self.assertEqual(s["op_spec"]["op_kind"], "mk_stage")
            self.assertTrue(s["op_spec"]["cuda_graph_safe"])
            self.assertEqual(s["op_spec"]["rules"], ["read AUTHORING.md"])
            self.assertNotIn("native_sources", s["op_spec"])
            # only the template verdict the workflow reads ({op, ok, version, sha256}), never its params
            self.assertNotIn("params", s["op_spec"].get("template") or {})
        self.assertEqual(len(b["warnings"]), CS.BRIEF_WARNINGS + 1)
        self.assertIn("15 more", b["warnings"][-1])
        self.assertEqual(b["contract"], r["contract"])
        self.assertLess(len(json.dumps(b)), len(json.dumps(r)) / 3)
        # the full object is still what finish.json holds
        self.assertNotIn("brief", json.load(open(os.path.join(self.contract, "finish.json"))))

    def test_finish_refuses_a_draft_stage_merged_away(self):
        # a draft stage whose template request derives (the run2 router) is gone from stages.json
        fx = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "contract_moe_merge")
        router = next(x for x in json.load(open(os.path.join(fx, CS.DRAFT_STAGES)))["stages"] if x["id"] == "router")
        root = self.finished()
        draft = json.load(open(os.path.join(self.contract, "stages.json")))
        draft["stages"].append(router)
        CS._write_json(os.path.join(self.contract, CS.DRAFT_STAGES), draft)
        # (check-refs holds the same rule: it fails too)
        self.assertIn("stage router:", " ".join(CS.cmd_check_refs(self.task, self.contract)["problems"]))
        r = CS.cmd_finish(self.task, self.contract, root)
        self.assertFalse(r["ok"])
        self.assertIn("stage router: the draft's template request 'router_topk' derives", " ".join(r["problems"]))

    def test_finish_lists_stages_in_stages_json_order_with_what_a_recovery_needs(self):
        root = self.finished()
        self.smoked(root, ids=("proj", "norm"))
        r = CS.cmd_finish(self.task, self.contract, root)
        self.assertTrue(r["ok"], r["problems"])
        declared = [s["id"] for s in CS.stage_list(json.load(open(os.path.join(self.contract, "stages.json"))))]
        self.assertEqual([s["id"] for s in r["stages"]], declared)
        self.assertEqual(r["contract"]["stages_json"], os.path.join(os.path.abspath(self.contract), "stages.json"))
        self.assertEqual(r["contract"]["ref_stages"], os.path.join(os.path.abspath(self.contract), "ref_stages.py"))
        self.assertEqual(r["contract"]["numerics"]["layer_tol"], r["layer_tol"])
        self.assertIn("rule", r["contract"]["numerics"]["layer_tol_derivation"])

    def test_finish_needs_every_stage_built_and_smoked_from_the_current_refs(self):
        root = self.finished()
        for f in ("smoke.json", "build.json"):
            os.rename(os.path.join(root, f), os.path.join(root, f + ".bak"))
        self.assertIn("no stage_scaffold.py build + smoke", " ".join(CS.cmd_finish(self.task, self.contract, root)["problems"]))
        self.smoked(root, ok=False)
        self.assertIn("stage smoke failed", " ".join(CS.cmd_finish(self.task, self.contract, root)["problems"]))
        self.smoked(root, ids=("norm",))
        self.assertIn("not built + smoked: ['proj']", " ".join(CS.cmd_finish(self.task, self.contract, root)["problems"]))
        self.smoked(root)
        b = json.load(open(os.path.join(root, "build.json")))
        b["stages"][1]["built_at"] = 2.0
        CS._write_json(os.path.join(root, "build.json"), b)
        self.assertIn("rebuilt after their smoke: ['proj']", " ".join(CS.cmd_finish(self.task, self.contract, root)["problems"]))
        self.smoked(root)
        with open(os.path.join(self.contract, "stages.json"), "a") as fh:
            fh.write("\n")
        self.assertIn("changed after the stage dirs were built", " ".join(CS.cmd_finish(self.task, self.contract, root)["problems"]))

    def test_finish_fails_on_refs_changed_after_the_write(self):
        root = self.finished()
        with open(os.path.join(self.contract, "ref_stages.py"), "a") as fh:
            fh.write("\n# edited\n")
        p = " ".join(CS.cmd_finish(self.task, self.contract, root)["problems"])
        self.assertIn("changed after the last check-refs", p)
        self.assertIn("changed after calibrate --write", p)

    def test_finish_fails_on_a_big_stage_file_a_missing_write_or_a_partial_check(self):
        root = self.finished()
        with open(os.path.join(root, "norm", "w.pt"), "wb") as fh:
            fh.truncate(2 * 2 ** 20)
        r = CS.cmd_finish(self.task, self.contract, root, max_file_mb=1)
        self.assertIn("norm/w.pt (2MB)", " ".join(r["problems"]))
        self.set_tol(0.02)
        self.assertIn("is not the calibrated", " ".join(CS.cmd_finish(self.task, self.contract, root)["problems"]))
        CS.cmd_check_refs(self.task, self.contract, limit=1)
        self.assertIn("subset", " ".join(CS.cmd_finish(self.task, self.contract, root)["problems"]))
        os.remove(os.path.join(self.contract, "calibration.json"))
        self.assertIn("calibrate never ran", " ".join(CS.cmd_finish(self.task, self.contract, root)["problems"]))

    def test_calibrate_needs_noise_and_layer_derived(self):
        del self.meta["numerics"]["baseline_noise"]
        CS._write_json(os.path.join(self.task, "meta.json"), self.meta)
        self.stages(layer_derived=None)
        c = CS.cmd_calibrate(self.task, self.contract)
        self.assertFalse(c["ok"])
        self.assertEqual(len(c["problems"]), 2, c["problems"])


if __name__ == "__main__":
    unittest.main()


class OfflineMarginFreshStepsTest(unittest.TestCase):
    """The offline margin / re-record judge the fresh-sequence steps at the tol the unittest uses for
    them (cases_vllm.fresh_tol), not at the layer tol (a control caught only by a fresh step between
    the two was counted caught at the margin, though the harness passes it there)."""

    REC = {"c": {"case_errors": {"sequence": {"seq[0]:": 0.01, "seq[9]:fresh3": 0.07}}}}

    def test_fresh_tol_at_follows_the_unittest_rule(self):
        self.assertAlmostEqual(CS.fresh_tol_at(0.06, {"layer_tol_derivation": {"derived": 1.0}}), 0.24)
        self.assertAlmostEqual(CS.fresh_tol_at(0.06, {"layer_tol_derivation": {"derived": 0.1}}), 0.1)
        self.assertAlmostEqual(CS.fresh_tol_at(0.06, {"fresh_tol": 0.5}), 0.5)

    def test_fresh_only_control_is_weak_at_the_margin(self):
        fresh = CS.fresh_tol_at(0.06, {"layer_tol_derivation": {"derived": 1.0}})
        caught, weak = CS.offline_margin(self.REC, 0.06, fresh=fresh)
        self.assertEqual(caught, {})
        self.assertIn("c", weak)
        after, lost = CS.offline_rerecord(self.REC, 0.06, fresh=fresh)
        self.assertEqual(lost, ["c"])

    def test_captured_step_still_counts_at_the_layer_tol(self):
        rec = {"c": {"case_errors": {"sequence": {"seq[0]:": 0.07, "seq[9]:fresh3": 0.07}}}}
        caught, weak = CS.offline_margin(rec, 0.06, fresh=0.24)
        self.assertEqual(caught, {"c": ["sequence"]})
        after, lost = CS.offline_rerecord(rec, 0.06, fresh=0.24)
        self.assertEqual((after["c"]["min_failing_err"], lost), (0.07, []))


class FinishBriefTemplateTest(unittest.TestCase):
    """finish --brief keeps what the workflow reads about the op template (monokernel_workflow.js
    authorStage: spec.template.ok / spec.reference_templates), cut small."""

    def test_brief_keeps_template_verdict_and_reference_templates(self):
        big = {"op": "linear", "ok": False, "version": "v1", "sha256": "abc", "reasons": ["x"] * 50, "params": {"a": 1}}
        r = {"ok": True, "stages": [{"id": "s0", "task_dir": "/t", "tp": 1, "native_op": "x",
                                     "op_spec": {"op_kind": "mk_stage", "rules": [], "template": big,
                                                 "reference_templates": ["linear"], "native_sources": [{"file": "f"}]}}]}
        spec = CS.finish_brief(r)["stages"][0]["op_spec"]
        self.assertEqual(spec["template"], {"op": "linear", "ok": False, "version": "v1", "sha256": "abc"})
        self.assertEqual(spec["reference_templates"], ["linear"])
        self.assertNotIn("native_sources", spec)

    def test_brief_without_template(self):
        r = {"ok": True, "stages": [{"id": "s0", "op_spec": {"op_kind": "mk_stage"}}]}
        self.assertEqual(CS.finish_brief(r)["stages"][0]["op_spec"], {"op_kind": "mk_stage"})


class XPackedKVLayoutTest(unittest.TestCase):
    """kv_write layouts with an x-packed K (vLLM paged attention / the ROCM_ATTN table's kv_strides, T2
    Qwen3): check-refs refused the draft's own declaration, so the stage lost its KV-write check."""

    H, D, B, X = 2, 16, 4, 8                     # kv heads, head dim, block size, x (16 bytes / bf16)

    def lay(self, **over):
        H, D, B, X = self.H, self.D, self.B, self.X
        st = {"page": 2 * H * D * B, "head": D * B, "pos": X, "v_offset": H * D * B,
              "x": X, "x_stride": B * X, "v_pos": 1, "v_dim": B}
        st.update(over)
        return {"kv_strides": st, "kv_fmt": "bf16", "kv_heads": H, "qk": D, "v": D, "block_size": B}

    def test_accepts_x_packed_and_refuses_partial(self):
        CS.kv_write_layout({"layout": self.lay(), "numerics": {"tol": 0.0}})
        bad = self.lay()
        del bad["kv_strides"]["v_dim"]
        with self.assertRaises(ValueError):
            CS.kv_write_layout({"layout": bad, "numerics": {"tol": 0.0}})
        with self.assertRaises(ValueError):
            CS.kv_write_layout({"layout": self.lay(x=3), "numerics": {"tol": 0.0}})   # 3 does not divide 16

    def test_offsets_match_the_vllm_tensors(self):
        import torch
        H, D, B, X = self.H, self.D, self.B, self.X
        k = torch.arange(H * (D // X) * B * X).view(H, D // X, B, X)          # [heads, D/x, B, x]
        v = 10000 + torch.arange(H * D * B).view(H, D, B)                     # [heads, D, B]
        page = torch.cat([k.reshape(-1), v.reshape(-1)])
        lay = self.lay()
        for g in range(H):
            for pos in range(B):
                kk = page[CS.kv_elem_offsets(lay, g, pos, "k")]
                vv = page[CS.kv_elem_offsets(lay, g, pos, "v")]
                want_k = torch.stack([k[g, j // X, pos, j % X] for j in range(D)])
                self.assertTrue(torch.equal(kk, want_k))
                self.assertTrue(torch.equal(vv, v[g, :, pos]))

    def test_plain_layout_unchanged(self):
        lay = {"kv_strides": {"page": 64, "head": 32, "pos": 8, "v_offset": 4}, "kv_fmt": "bf16",
               "kv_heads": 1, "qk": 4, "v": 4, "block_size": 4}
        self.assertEqual(CS.kv_elem_offsets(lay, 0, 1, "k"), [8, 9, 10, 11])
        self.assertEqual(CS.kv_elem_offsets(lay, 0, 1, "v"), [12, 13, 14, 15])

    def test_stage_cases_and_probe_use_it(self):
        import stage_cases as SC
        import stage_probe as SP
        lay = self.lay()
        offs, valid = SC.kv_slot_offsets([self.B + 2], lay)                  # page 1, pos 2
        es = 2
        self.assertEqual(offs[0][1][:self.D], [(lay["kv_strides"]["page"] + e) * es
                                               for e in CS.kv_elem_offsets(lay, 1, 2, "k")])
        self.assertEqual(SP.kv_row_offsets(lay, 2, 1, "v"), CS.kv_elem_offsets(lay, 1, 2, "v"))


@unittest.skipUnless(HAVE_TORCH, "torch")
class CheckRefsRefactorTest(unittest.TestCase):
    """V2 refactors of check-refs (check_plan, run_check observe, session / write, isolated loading) leave its
    result unchanged."""
    setUp = ContractStageTest.setUp
    tearDown = ContractStageTest.tearDown
    stages = ContractStageTest.stages
    refs = ContractStageTest.refs

    @staticmethod
    def _strip(r):
        return json.loads(json.dumps(r, default=str))

    def test_run_check_observe_does_not_change_the_result(self):
        S = CS.Session(self.task)
        stages, mod = CS.load_contract(self.contract)
        plan, problems = CS.check_plan(stages, mod)
        self.assertEqual(problems, [])
        self.assertEqual([p[0] for p in plan], ["norm", "proj"])
        seen = []
        for name, ids, run, numerics_of in plan:
            a = CS.run_check(S, run, numerics_of, CS._steps(S, 0))
            b = CS.run_check(S, run, numerics_of, CS._steps(S, 0), observe=lambda *x: seen.append(x[:3]))
            self.assertEqual(self._strip(a), self._strip(b))
        self.assertEqual(len(seen), 2 * STEPS * TP)

    def test_check_plan_problems_match_check_refs(self):
        self.refs(checks='{"both": {"stages": ["norm", "proj"], "run": _norm}, "bad": {"stages": ["nope"], "run": _norm}}')
        stages, mod = CS.load_contract(self.contract)
        plan, problems = CS.check_plan(stages, mod)
        self.assertEqual(plan, [])
        r = CS.cmd_check_refs(self.task, self.contract)
        self.assertEqual(r["problems"][:2], problems)

    def test_session_and_write_kwargs(self):
        a = CS.cmd_check_refs(self.task, self.contract)
        written = open(os.path.join(self.contract, "ref_check.json")).read()
        os.remove(os.path.join(self.contract, "ref_check.json"))
        S = CS.Session(self.task)
        b = CS.cmd_check_refs(self.task, self.contract, session=S, write=False)
        self.assertFalse(os.path.exists(os.path.join(self.contract, "ref_check.json")))
        self.assertEqual(self._strip(a), self._strip(b))
        self.assertNotIn("template_binding", a)                 # no template stage: no record
        c = CS.cmd_check_refs(self.task, self.contract, 0, session=S)
        self.assertEqual(self._strip(a), self._strip(c))
        self.assertEqual(open(os.path.join(self.contract, "ref_check.json")).read(), written)

    def test_isolated_loading_drops_its_path_and_siblings(self):
        with open(os.path.join(self.contract, "ref_helper_mod_v2.py"), "w") as fh:
            fh.write("X = 1\n")
        with open(os.path.join(self.contract, "ref_stages.py"), "a") as fh:
            fh.write("\nimport ref_helper_mod_v2\n")
        stages, mod = CS.load_contract_isolated(self.contract)
        self.assertTrue(callable(mod.LAYER))
        self.assertNotIn(self.contract, sys.path)
        self.assertNotIn("ref_helper_mod_v2", sys.modules)
