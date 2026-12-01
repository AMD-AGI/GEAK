"""contract_stage.py fit-params (V2) on a synthetic TP2 layer (torch, CPU): RMSNorm with an op template, then a
row-parallel projection. The capture rounds the norm once at the output (rmsnorm ``norm_fmt ""``); the Contract
starts from ``norm_fmt "bf16"``."""

import hashlib
import json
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

H, TP, STEPS, EPS = 64, 2, 3, 1e-6

REFS = '''
import json
import os
import ref_stage_lib as L

_STAGES = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stages.json")))
_OP = L.TemplateParams(_STAGES)
{binding}

def _norm(S, i):
    {norm_body}
    for r in S.ranks:
        b = S.boundary(r, i, "norm")
        yield r, "out", {scale} * L.rmsnorm(b["args"][0], S.w(r, "norm.weight"), 1e-6, norm_fmt=NORM_FMT), b["out"]

def _proj(S, i):
    total = sum(L.linear(S.boundary(r, i, "proj")["args"][0], S.w(r, "proj.weight")) for r in S.ranks)
    for r in S.ranks:
        yield r, "out", total, S.boundary(r, i, "proj")["out"]

def _layer(S, i):
    for r in S.ranks:
        n = L.rmsnorm(S.step(r, i)["args"][0], S.w(r, "norm.weight"), 1e-6, norm_fmt=NORM_FMT)
        n = n.to(S.step(r, i)["out"].dtype)
        total = sum(L.linear(n, S.w(q, "proj.weight")) for q in S.ranks)
        yield r, "out", total, S.step(r, i)["out"]

CHECKS = {{"norm": {{"stages": ["norm"], "run": _norm}}, "proj": {{"stages": ["proj"], "run": _proj}}}}
LAYER = _layer

STAGE_IO = {{
    "norm": {{"inputs": lambda S, i, r: {{"x": S.boundary(r, i, "norm")["args"][0]}},
             "ref": lambda S, i, X, r: L.rmsnorm(X[r]["x"], S.w(r, "norm.weight"), 1e-6, norm_fmt=NORM_FMT),
             "native": lambda layer, x: layer.norm(x)}},
    "proj": {{"inputs": lambda S, i, r: {{"n": S.boundary(r, i, "proj")["args"][0]}},
             "ref": lambda S, i, X, r: sum(L.linear(X[q]["n"], S.w(q, "proj.weight")) for q in X),
             "native": lambda layer, n: layer.proj(n)}},
}}
'''

BOUND = 'NORM_FMT = _OP("norm", "norm_fmt") or None\nSUM_FMT = _OP("norm", "sum_fmt")'
LITERAL = 'NORM_FMT = "bf16"'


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


def make_fixture(root, norm_fmt="bf16", norm_tol=0.01):
    """(task, contract): the synthetic layer, captured with norm_fmt "" (one rounding at the output)."""
    task = os.path.join(root, "layers", "t_task")
    contract = os.path.join(root, "contracts", "k")
    os.makedirs(contract)
    g = torch.Generator().manual_seed(0)
    nw = (1 + 0.1 * torch.randn(H, generator=g)).to(torch.bfloat16)
    pw = [(torch.randn(H, H, generator=g) / 8).to(torch.bfloat16) for _ in range(TP)]
    steps = [[] for _ in range(TP)]
    for i in range(STEPS):
        x = torch.randn(4, H, generator=g).to(torch.bfloat16)
        xd = x.double()
        n = (xd * (xd.pow(2).mean(-1, keepdim=True) + EPS).rsqrt() * nw.double()).to(torch.bfloat16)
        out = sum(n.double() @ w.double().t() for w in pw).to(torch.bfloat16)
        for r in range(TP):
            steps[r].append({"args": [x.clone()], "kwargs": {}, "out": out.clone(), "extra": {},
                             "boundaries": {"norm": [{"args": [x.clone()], "kwargs": {}, "out": n.clone()}],
                                            "proj": [{"args": [n.clone()], "kwargs": {}, "out": out.clone()}]}})
    for d in ("reference_io", "layer_weights"):
        os.makedirs(os.path.join(task, d))
    for r in range(TP):
        torch.save({"layer": "m:L", "boundaries": ["norm", "proj"], "steps": steps[r]},
                   os.path.join(task, "reference_io", f"rank{r}.pt"))
        torch.save({"params": {"norm.weight": nw, "proj.weight": pw[r]}, "buffers": {}, "attrs": {}, "deep": {}},
                   os.path.join(task, "layer_weights", f"rank{r}.pt"))
    CS._write_json(os.path.join(task, "meta.json"), {
        "tp": TP, "tol": 0.02, "framework": {"name": "vllm", "version": "9.9.9", "src_commit": "abcdef1234567"},
        "numerics": {"baseline_noise": {"max_rel_err": 0.0}}})
    write_stages(contract, norm_fmt=norm_fmt, norm_tol=norm_tol)
    return task, contract


def write_stages(contract, norm_fmt="bf16", norm_tol=0.01, draft=True):
    doc = {"numerics": {"layer_derived": 0.05},
           "stages": [{"id": "norm", "numerics": {"tol": norm_tol}, "inputs": [{"name": "x"}],
                       "outputs": [{"name": "out"}], "note": "the input norm",
                       "template": {"op": "rmsnorm", "op_params": {"eps": 1e-6, "sum_fmt": "", "norm_fmt": norm_fmt,
                                                                   "weight_fmt": "bf16", "unit_offset": False}}},
                      {"id": "proj", "tp": TP, "numerics": {"out": {"tol": 0.02}}, "inputs": [{"name": "n"}],
                       "outputs": [{"name": "out"}]}]}
    CS._write_json(os.path.join(contract, "stages.json"), doc)
    if draft:
        CS._write_json(os.path.join(contract, CS.DRAFT_STAGES), doc)


def write_refs(contract, binding=BOUND, norm_body="pass", scale="1.0"):
    with open(os.path.join(contract, "ref_stages.py"), "w") as fh:
        fh.write(REFS.format(binding=binding, norm_body=norm_body, scale=scale))


def read(path):
    with open(path, "rb") as fh:
        return fh.read()


@unittest.skipUnless(HAVE_TORCH, "torch")
class FitParamsTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.task, self.c = make_fixture(self.root)
        write_refs(self.c)
        self.quiet = lambda m: None

    def tearDown(self):
        shutil.rmtree(self.root)

    def fit(self, **kw):
        kw.setdefault("mode", "all")      # the V2 behaviour (U4: --all); auto is tested in AutoModeTest
        return CF.fit_params(self.task, self.c, log=self.quiet, **kw)

    def test_recovers_the_captured_value_and_writes_the_record(self):
        draft_before = read(os.path.join(self.c, CS.DRAFT_STAGES))
        ref_before = read(os.path.join(self.c, "ref_stages.py"))
        r = self.fit()
        self.assertEqual(r["verdict"], "PASS", r["problems"])
        rec = r["stages"]["norm"]
        self.assertEqual(rec["status"], "changed")
        self.assertEqual(rec["mode"], "grid")
        self.assertEqual(rec["bound_keys"], ["sum_fmt", "norm_fmt"])
        self.assertEqual(rec["not_observable"], ["sum_fmt"])         # read, but changes no reference
        self.assertEqual(rec["selected"], {"sum_fmt": "", "norm_fmt": ""})
        self.assertEqual(rec["changed"], {"norm_fmt": {"from": "bf16", "to": ""}})
        self.assertEqual(rec["checks"], ["norm"])
        self.assertTrue(rec["selected_result"]["ok"])
        self.assertEqual(r["stages"].get("proj"), None)               # no template: not fitted
        # stages.json: the value, the fit record and the note; nothing else in the contract changed
        st = json.load(open(os.path.join(self.c, "stages.json")))["stages"][0]
        self.assertEqual(st["template"]["op_params"]["norm_fmt"], "")
        self.assertEqual(st["template"]["fit"]["fields"], {"norm_fmt": {"from": "bf16", "to": ""}})
        self.assertIn("vllm 9.9.9", st["template"]["fit"]["framework"])
        self.assertTrue(st["note"].startswith("the input norm fit-params: op_params norm_fmt 'bf16' -> ''"), st["note"])
        self.assertEqual(st["numerics"], {"tol": 0.01})                # numerics never edited
        self.assertEqual(read(os.path.join(self.c, CS.DRAFT_STAGES)), draft_before)
        self.assertEqual(read(os.path.join(self.c, "ref_stages.py")), ref_before)
        self.assertFalse(os.path.isdir(os.path.join(self.c, CF.WORK_DIR, "work")))
        # ref_check.json was refreshed by the final check-refs and passes for the current files
        chk = json.load(open(os.path.join(self.c, "ref_check.json")))
        self.assertTrue(chk["ok"], chk["problems"])
        self.assertEqual(chk["refs_sha"], CS.refs_sha(self.c))
        self.assertEqual(r["refs_sha_after"], CS.refs_sha(self.c))
        self.assertNotEqual(r["refs_sha_before"], r["refs_sha_after"])
        self.assertTrue(r["check_refs_after"]["ok"])
        # the error is check-refs' own on a contract written with the selected value
        self.assertAlmostEqual(rec["selected_result"]["checks"]["norm"]["max_err"], chk["checks"]["norm"]["max_err"],
                               delta=1e-12 * max(1.0, chk["checks"]["norm"]["max_err"]))
        self.assertEqual(rec["selected_result"]["checks"]["norm"]["cases"], chk["checks"]["norm"]["cases"])
        # the record files
        fp = json.load(open(os.path.join(self.c, CS.FIT_FILE)))
        self.assertEqual(fp["schema"], "mk_fit_params/1")
        self.assertEqual((fp["steps"], fp["ranks"]), (STEPS, TP))
        self.assertEqual(json.load(open(os.path.join(self.c, CS.DELTA_FILE)))["deltas"], [])  # no backend table
        self.assertEqual(read(os.path.join(self.c, CF.WORK_DIR, "stages.before.json"))[:1], b"{")

    def test_every_candidate_runs_every_step_and_rank(self):
        r = self.fit()
        for c in r["stages"]["norm"]["candidates"]:
            if c["ok"]:
                self.assertEqual(c["checks"]["norm"]["cases"], STEPS * TP)
            else:
                self.assertEqual(c.get("screened_out_at"), 0)

    def test_a_table_value_is_recorded_as_a_delta_and_wins_ties(self):
        tinfo = {"backend": "vllm/fake", "commit": "1234567890", "rules": {}, "reasons": []}
        table = {"eps": 1e-6, "sum_fmt": "", "norm_fmt": "bf16", "weight_fmt": "bf16", "unit_offset": False}
        with mock.patch.object(CF, "_table", return_value=(table, tinfo)):
            r = self.fit()
        rec = r["stages"]["norm"]
        self.assertEqual(rec["table"], {"sum_fmt": "", "norm_fmt": "bf16"})
        self.assertEqual(rec["selected"]["norm_fmt"], "")             # measured beats the table
        d = json.load(open(os.path.join(self.c, CS.DELTA_FILE)))["deltas"]
        self.assertEqual([(x["field"], x["table_value"], x["fitted_value"], x["table_commit"]) for x in d],
                         [("norm_fmt", "bf16", "", "1234567890")])
        # a tie (sum_fmt changes no reference) goes to the table's value, never to a template default
        table2 = dict(table, sum_fmt="bf16", norm_fmt="")
        write_stages(self.c, norm_fmt="")
        with mock.patch.object(CF, "_table", return_value=(table2, tinfo)):
            r = self.fit()
        rec = r["stages"]["norm"]
        self.assertIn("sum_fmt", rec["not_observable"])
        self.assertEqual(rec["selected"], {"sum_fmt": "", "norm_fmt": ""})   # not observable: kept as it is
        self.assertEqual(rec["status"], "confirmed")

    def test_the_current_values_are_evaluated_once(self):
        """A stage holding a switch its reference never reads (out_in_fmt) and a table giving the current values (the
        aligned case): the current values are one candidate, not run again as the table's or a grid vector."""
        p = os.path.join(self.c, "stages.json")
        doc = json.load(open(p))
        doc["stages"][0]["template"]["op_params"]["out_in_fmt"] = ""
        CS._write_json(p, doc)
        tinfo = {"backend": "vllm/fake", "commit": "1234567890", "rules": {}, "reasons": []}
        table = {"eps": 1e-6, "sum_fmt": "", "norm_fmt": "bf16", "out_in_fmt": "", "weight_fmt": "bf16",
                 "unit_offset": False}
        runs, real = [], CF.Fitter.evaluate

        def spy(F, sid, d, checks, layer=False, every_check=False):
            if not layer:
                st = next(s for s in CS.stage_list(d) if s.get("id") == sid)
                runs.append(CF._vkey({k: st["template"]["op_params"][k] for k in ("sum_fmt", "norm_fmt")}))
            return real(F, sid, d, checks, layer=layer, every_check=every_check)

        with mock.patch.object(CF, "_table", return_value=(table, tinfo)), \
                mock.patch.object(CF.Fitter, "evaluate", spy):
            r = self.fit()
        rec = r["stages"]["norm"]
        self.assertEqual((rec["bound_keys"], rec["unbound_keys"]), (["sum_fmt", "norm_fmt"], ["out_in_fmt"]))
        self.assertEqual(len(runs), len(set(runs)), "the same switch values evaluated twice")
        self.assertEqual(rec["evaluated"], len(runs))
        self.assertEqual(rec["evaluated"], len(rec["domain"]["sum_fmt"]["values"]) * len(rec["domain"]["norm_fmt"]["values"]))
        vecs = [CF._vkey(c["op_params"]) for c in rec["candidates"]]
        self.assertEqual(len(vecs), len(set(vecs)))
        self.assertEqual(rec["selected"], {"sum_fmt": "", "norm_fmt": ""})
        self.assertEqual(rec["changed"], {"norm_fmt": {"from": "bf16", "to": ""}})
        self.assertEqual(rec["table_result"]["origin"], "baseline")    # the table's vector = the current values
        # greedy (over the cap): the walk starts at the current values without evaluating them again
        write_stages(self.c)
        doc = json.load(open(p))
        doc["stages"][0]["template"]["op_params"]["out_in_fmt"] = ""
        CS._write_json(p, doc)
        runs.clear()
        with mock.patch.object(CF, "_table", return_value=(table, tinfo)), \
                mock.patch.object(CF.Fitter, "evaluate", spy):
            r = self.fit(cap=3)
        rec = r["stages"]["norm"]
        self.assertEqual(rec["mode"], "greedy")
        self.assertEqual(len(runs), len(set(runs)), "the same switch values evaluated twice")
        self.assertLessEqual(rec["evaluated"], 3)

    def test_greedy_moves_from_the_pass_start_so_a_coupled_switch_is_recovered(self):
        """Over the cap: one wrong switch (norm_fmt) whose effect is coupled with another (sum_fmt). A walk that moves
        sum_fmt first ("" halves the error at norm_fmt "bf16") and then tries norm_fmt from there never sees the
        right pair; every single-key move from the pass's start does, in the first pass."""
        write_refs(self.c, binding='NORM_FMT = None\n_A, _B = _OP("norm", "sum_fmt"), _OP("norm", "norm_fmt")\n'
                                   'SCALE = 1.0 + {("bf16", "bf16"): 0.004, ("", "bf16"): 0.002, ("bf16", ""): 0.0}'
                                   '.get((_A, _B), 0.008)', scale="SCALE")
        p = os.path.join(self.c, "stages.json")
        doc = json.load(open(p))
        doc["stages"][0]["template"]["op_params"].update(sum_fmt="bf16", norm_fmt="bf16")
        CS._write_json(p, doc)
        r = self.fit(cap=3)
        rec = r["stages"]["norm"]
        self.assertEqual(rec["mode"], "greedy")
        self.assertEqual(rec["order"], ["sum_fmt", "norm_fmt"])
        self.assertEqual(rec["selected"], {"sum_fmt": "bf16", "norm_fmt": ""})
        self.assertEqual(rec["changed"], {"norm_fmt": {"from": "bf16", "to": ""}})
        self.assertTrue(rec["selected_result"]["bit_exact"])
        self.assertEqual(r["verdict"], "PASS", r["problems"])

    def test_tie_rule_prefers_the_table(self):
        F = CF.Fitter(self.task, self.c, log=self.quiet)
        base = {"k": "a"}
        rs = [{"op_params": {"k": "a"}, "ok": True, "bit_exact": False, "score": 0.5},
              {"op_params": {"k": "b"}, "ok": True, "bit_exact": False, "score": 0.5},
              {"op_params": {"k": "c"}, "ok": True, "bit_exact": False, "score": 0.4}]
        cands = {"k": ("a", "b", "c")}
        self.assertEqual([r["op_params"]["k"] for r in F.rank(rs, {"k": "b"}, base, cands)], ["c", "b", "a"])
        rs[2]["score"] = 0.5
        self.assertEqual(F.rank(rs, {"k": "b"}, base, cands)[0]["op_params"], {"k": "b"})
        self.assertEqual(F.rank(rs, None, base, cands)[0]["op_params"], {"k": "a"})      # then the baseline
        rs[0]["bit_exact"] = True
        self.assertEqual(F.rank(rs, {"k": "b"}, base, cands)[0]["op_params"], {"k": "a"})  # bit-exact first
        rs[1]["ok"] = False
        self.assertNotIn({"k": "b"}, [r["op_params"] for r in F.rank(rs, None, base, cands)])

    def test_confirmed_leaves_the_contract_alone(self):
        write_stages(self.c, norm_fmt="")
        sj = read(os.path.join(self.c, "stages.json"))
        r = self.fit()
        self.assertEqual(r["stages"]["norm"]["status"], "confirmed")
        self.assertEqual(r["verdict"], "PASS")
        self.assertFalse(r["written"])
        self.assertEqual(read(os.path.join(self.c, "stages.json")), sj)

    def test_a_literal_reference_is_unbound_and_nothing_changes(self):
        write_refs(self.c, binding=LITERAL)
        sj = read(os.path.join(self.c, "stages.json"))
        r = self.fit()
        rec = r["stages"]["norm"]
        self.assertEqual(rec["status"], "unbound")
        self.assertEqual(rec["bound_keys"], [])
        self.assertEqual(rec["unbound_keys"], ["sum_fmt", "norm_fmt"])
        self.assertEqual(read(os.path.join(self.c, "stages.json")), sj)
        # check-refs warns about it (a record; the verdict is unchanged)
        chk = CS.cmd_check_refs(self.task, self.c, write=False)
        self.assertTrue(chk["ok"], chk["problems"])
        self.assertEqual(chk["template_binding"]["norm"]["read"], [])
        self.assertTrue(any("['norm']" in w and "TemplateParams" in w for w in chk["warnings"]), chk["warnings"])
        write_refs(self.c)
        chk = CS.cmd_check_refs(self.task, self.c, write=False)
        self.assertEqual(chk["template_binding"]["norm"], {"op": "rmsnorm", "read": ["sum_fmt", "norm_fmt"],
                                                           "unread": []})
        self.assertFalse(any("TemplateParams" in w for w in chk["warnings"]))

    def test_the_untouched_draft_reference_gets_no_binding_record(self):
        write_refs(self.c, binding=LITERAL)
        shutil.copy(os.path.join(self.c, "ref_stages.py"), os.path.join(self.c, CS.DRAFT_REF))
        chk = CS.cmd_check_refs(self.task, self.c, write=False)
        self.assertNotIn("template_binding", chk)
        self.assertFalse(any("TemplateParams" in w for w in chk["warnings"]))

    def test_no_candidate_in_tol_is_uncovered_and_untouched(self):
        write_refs(self.c, scale="1.1")
        sj = read(os.path.join(self.c, "stages.json"))
        r = self.fit()
        rec = r["stages"]["norm"]
        self.assertEqual(r["verdict"], "UNCOVERED")
        self.assertEqual(rec["status"], "uncovered")
        self.assertIn("template switches do not cover the numerics of vllm 9.9.9", rec["why"])
        self.assertEqual(read(os.path.join(self.c, "stages.json")), sj)
        self.assertEqual(r["refs_sha_after"], r["refs_sha_before"])
        with mock.patch.object(sys, "argv", ["x"]):
            rc = CS.main(["fit-params", "--task", self.task, "--contract", self.c])
        self.assertNotEqual(rc, 0)

    def test_fit_fails_skip_is_rechecked_against_fit_params_json(self):
        write_refs(self.c, scale="1.1")
        self.fit()
        doc = json.load(open(os.path.join(self.c, "stages.json")))
        st = doc["stages"][0]
        st.pop("template")
        st["template_skip"] = "fit fails: the backend's norm has a rounding the template has no switch for"
        CS._write_json(os.path.join(self.c, "stages.json"), doc)
        # the architect models the new behaviour in the reference itself (no template to read it from)
        write_refs(self.c, binding='NORM_FMT = _OP("norm", "norm_fmt", None)')
        p, _ = CS.template_keep_problems(self.c)
        self.assertTrue(any("written for another" in x for x in p), p)       # stale: the files changed since
        r = self.fit()                                                       # carries the record forward
        self.assertEqual(r["stages"]["norm"]["status"], "uncovered")
        self.assertIn("carried_from", r["stages"]["norm"])
        self.assertEqual(CS.template_keep_problems(self.c)[0], [])
        os.remove(os.path.join(self.c, CS.FIT_FILE))
        self.assertTrue(any("no fit_params.json" in x for x in CS.template_keep_problems(self.c)[0]))

    def test_a_fit_fails_stage_does_not_block_another_stage_s_fit(self):
        # norm is uncovered; proj carries a (synthetic) template whose norm_fmt the reference reads: "" is right
        doc = json.load(open(os.path.join(self.c, "stages.json")))
        doc["stages"][1]["template"] = {"op": "rmsnorm", "op_params": {"norm_fmt": "bf16", "sum_fmt": ""}}
        CS._write_json(os.path.join(self.c, "stages.json"), doc)
        CS._write_json(os.path.join(self.c, CS.DRAFT_STAGES), doc)
        src = REFS.format(binding=BOUND, norm_body="pass", scale="1.1").replace(
            'yield r, "out", total, S.boundary(r, i, "proj")["out"]',
            'yield r, "out", total * (1.0 if _OP("proj", "norm_fmt") == "" else 1.1), S.boundary(r, i, "proj")["out"]')
        with open(os.path.join(self.c, "ref_stages.py"), "w") as fh:
            fh.write(src)
        r = self.fit()
        self.assertEqual(r["verdict"], "UNCOVERED")
        self.assertEqual({s: x["status"] for s, x in r["stages"].items()}, {"norm": "uncovered", "proj": "changed"})
        self.assertFalse(r["written"])
        # step 3a: the architect drops norm's template ("fit fails:") and models it in the reference
        doc = json.load(open(os.path.join(self.c, "stages.json")))
        st = doc["stages"][0]
        st.pop("template")
        st["template_skip"] = "fit fails: the backend's norm has a rounding the template has no switch for"
        CS._write_json(os.path.join(self.c, "stages.json"), doc)
        src2 = src.replace('NORM_FMT = _OP("norm", "norm_fmt") or None\nSUM_FMT = _OP("norm", "sum_fmt")',
                           "NORM_FMT = None").replace("1.1 * L.rmsnorm", "1.0 * L.rmsnorm")
        self.assertNotEqual(src2, src)
        with open(os.path.join(self.c, "ref_stages.py"), "w") as fh:
            fh.write(src2)
        r = self.fit()
        self.assertEqual(r["verdict"], "PASS", (r["problems"], r.get("check_refs_after")))
        self.assertTrue(r["written"])
        self.assertIn("carried_from", r["stages"]["norm"])
        self.assertEqual(r["stages"]["proj"]["status"], "changed")
        self.assertEqual(json.load(open(os.path.join(self.c, "stages.json")))["stages"][1]["template"]["op_params"]
                         ["norm_fmt"], "")
        fp = json.load(open(os.path.join(self.c, CS.FIT_FILE)))
        self.assertNotIn("pending", fp)
        self.assertEqual(fp["refs_sha_after"], CS.refs_sha(self.c))
        self.assertEqual(CS.template_keep_problems(self.c)[0], [])
        self.assertTrue(CS.cmd_check_refs(self.task, self.c, write=False)["ok"])

    def test_a_failing_final_check_refs_restores_fit_params_json_too(self):
        self.fit(dry_run=True)
        fp = read(os.path.join(self.c, CS.FIT_FILE))
        seen = []
        real = CS.cmd_check_refs

        def failing(*a, **k):
            seen.append(json.load(open(os.path.join(self.c, CS.FIT_FILE))))
            return dict(real(*a, **k), ok=False, problems=["x"])
        with mock.patch.object(CS, "cmd_check_refs", side_effect=failing):
            with mock.patch.object(CF, "_write_bytes", wraps=CF._write_bytes) as w:
                r = self.fit()
        self.assertEqual(r["verdict"], "FAIL")
        # check-refs saw the record of the stages.json it judged; then the old file came back before the FAIL record
        self.assertEqual(seen[0]["pending"], "the final check-refs")
        self.assertNotEqual(seen[0]["refs_sha_after"], r["refs_sha_after"])
        self.assertEqual(r["refs_sha_after"], CS.refs_sha(self.c))
        self.assertIn(mock.call(os.path.join(self.c, CS.FIT_FILE), fp), w.call_args_list)   # byte for byte
        self.assertNotEqual(read(os.path.join(self.c, CS.FIT_FILE)), fp)    # the FAIL record replaces it
        self.assertEqual(json.load(open(os.path.join(self.c, CS.FIT_FILE)))["verdict"], "FAIL")

    def test_a_switch_seen_only_after_step_0_is_fitted_not_unobservable(self):
        # the reference applies norm_fmt only on steps >= 1: step 0 is identical for every value, but "bf16" fails
        # the tight tol later and "" passes
        write_stages(self.c, norm_tol=0.003)
        write_refs(self.c, norm_body="global NORM_FMT\n    fmt = _OP('norm', 'norm_fmt') or None\n"
                                     "    NORM_FMT = fmt if i > 0 else None")
        self.assertFalse(CS.cmd_check_refs(self.task, self.c, write=False)["ok"])
        r = self.fit()
        rec = r["stages"]["norm"]
        self.assertEqual(rec["status"], "changed", rec.get("why"))
        self.assertNotIn("norm_fmt", rec["not_observable"])
        self.assertEqual(rec["changed"], {"norm_fmt": {"from": "bf16", "to": ""}})
        self.assertEqual(r["verdict"], "PASS", r["problems"])
        self.assertTrue(CS.cmd_check_refs(self.task, self.c, write=False)["ok"])

    def test_a_failing_baseline_is_never_not_observable(self):
        # every value of both switches gives the same references and every candidate fails: uncovered, not PASS
        write_refs(self.c, scale="1.1", binding='NORM_FMT = None\n_OP("norm", "norm_fmt")\n_OP("norm", "sum_fmt")')
        r = self.fit()
        rec = r["stages"]["norm"]
        self.assertEqual(rec["bound_keys"], ["sum_fmt", "norm_fmt"])
        self.assertEqual(rec["not_observable"], [])
        self.assertEqual(rec["status"], "uncovered")
        self.assertEqual(r["verdict"], "UNCOVERED")

    def test_the_allreduce_rounding_is_judged_against_the_allreduce_table(self):
        # @allreduce.round is never a key of the stage's own table: its table value is the draft's all-reduce
        # table's (draft_report.json backends), cited with that table and commit
        doc = json.load(open(os.path.join(self.c, "stages.json")))
        doc["stages"][0]["template"]["op_params"]["norm_fmt"] = ""
        doc["stages"][0]["allreduce"] = {"round": "trunc"}
        CS._write_json(os.path.join(self.c, "stages.json"), doc)
        CS._write_json(os.path.join(self.c, CS.DRAFT_STAGES), doc)
        CS._write_json(os.path.join(self.c, "draft_report.json"),
                       {"backends": {"ar": "aiter_custom", "ar_round": "trunc",
                                     "ar_round_source": "backend_table_derived"}})
        write_refs(self.c, scale='(1.1 if _OP.allreduce_round("norm") == "trunc" else 1.0)')
        cands = {"norm_fmt": ("", "bf16"), CS.AR_KEY: ("rne", "trunc")}
        tinfo = {"backend": "vllm/fake", "commit": "1234567890", "rules": {}, "reasons": []}
        table = {"eps": 1e-6, "sum_fmt": "", "norm_fmt": "", "weight_fmt": "bf16", "unit_offset": False}
        with mock.patch.object(CS, "template_candidates", return_value=cands), \
                mock.patch.object(CF, "_table", return_value=(table, tinfo)):
            r = self.fit()
        rec = r["stages"]["norm"]
        self.assertEqual(r["verdict"], "PASS", (r["problems"], r.get("check_refs_after")))
        self.assertEqual(rec["changed"], {CS.AR_KEY: {"from": "trunc", "to": "rne"}})
        self.assertEqual(rec["table"], {"norm_fmt": "", CS.AR_KEY: "trunc"})
        self.assertEqual(rec["table_sources"][CS.AR_KEY]["table"], "vllm/tp_all_reduce")
        self.assertEqual(rec["table_sources"]["norm_fmt"], {"table": "vllm/fake", "table_commit": "1234567890"})
        self.assertEqual(rec["domain"][CS.AR_KEY]["from"]['"trunc"'], ["template", "table", "baseline"])
        ar_commit = rec["ar_table"]["commit"]
        self.assertTrue(ar_commit)
        d = json.load(open(os.path.join(self.c, CS.DELTA_FILE)))["deltas"]
        self.assertEqual([(x["table"], x["table_commit"], x["field"], x["table_value"], x["fitted_value"]) for x in d],
                         [("vllm/tp_all_reduce", ar_commit, CS.AR_KEY, "trunc", "rne")])
        st = json.load(open(os.path.join(self.c, "stages.json")))["stages"][0]
        self.assertEqual(st["allreduce"]["round"], "rne")
        self.assertEqual(st["template"]["fit"]["allreduce_table"],
                         {"table": "vllm/tp_all_reduce", "table_commit": ar_commit})
        self.assertIn(f"knowledge table vllm/tp_all_reduce is based on {ar_commit}", st["note"])
        self.assertNotIn("vllm/fake", st["note"])
        # without an all-reduce table value: no table value is invented for the field (null in the delta)
        doc["stages"][0]["allreduce"] = {"round": "trunc"}
        CS._write_json(os.path.join(self.c, "stages.json"), doc)
        os.remove(os.path.join(self.c, "draft_report.json"))
        with mock.patch.object(CS, "template_candidates", return_value=cands), \
                mock.patch.object(CF, "_table", return_value=(table, tinfo)):
            r = self.fit()
        rec = r["stages"]["norm"]
        self.assertEqual(rec["table"], {"norm_fmt": ""})
        self.assertEqual(rec["table_missing"], [CS.AR_KEY])
        self.assertEqual(rec["domain"][CS.AR_KEY]["from"]['"trunc"'], ["template", "baseline"])
        d = json.load(open(os.path.join(self.c, CS.DELTA_FILE)))["deltas"]
        self.assertEqual([(x["table"], x["field"], x["table_value"], x["fitted_value"]) for x in d],
                         [(None, CS.AR_KEY, None, "rne")])

    def test_a_stub_reference_is_not_runnable(self):
        write_refs(self.c, norm_body='raise NotImplementedError("draft stub")')
        r = self.fit()
        self.assertEqual(r["stages"]["norm"]["status"], "reference_not_runnable")
        self.assertEqual(r["verdict"], "PASS")

    def test_over_the_cap_is_greedy_within_the_cap(self):
        r = self.fit(cap=3)
        rec = r["stages"]["norm"]
        self.assertEqual(rec["mode"], "greedy")
        self.assertLessEqual(rec["evaluated"], 3)
        self.assertEqual(rec["selected"]["norm_fmt"], "")

    def test_dry_run_writes_only_fit_params_json(self):
        sj = read(os.path.join(self.c, "stages.json"))
        r = self.fit(dry_run=True)
        self.assertEqual(r["stages"]["norm"]["status"], "changed")
        self.assertEqual(read(os.path.join(self.c, "stages.json")), sj)
        self.assertFalse(os.path.exists(os.path.join(self.c, CS.DELTA_FILE)))
        self.assertTrue(json.load(open(os.path.join(self.c, CS.FIT_FILE)))["dry_run"])

    def test_a_failing_final_check_refs_restores_byte_for_byte(self):
        sj = read(os.path.join(self.c, "stages.json"))
        CS.cmd_check_refs(self.task, self.c)
        chk = read(os.path.join(self.c, "ref_check.json"))
        real = CS.cmd_check_refs
        with mock.patch.object(CS, "cmd_check_refs",
                               side_effect=lambda *a, **k: dict(real(*a, **k), ok=False, problems=["x"])):
            r = self.fit()
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(read(os.path.join(self.c, "stages.json")), sj)
        self.assertEqual(read(os.path.join(self.c, "ref_check.json")), chk)

    def test_finish_records_the_fit(self):
        self.fit()
        s = CS.fit_summary(self.c)
        self.assertTrue(s["ran"])
        self.assertTrue(s["consistent"])
        self.assertEqual(s["stages"]["norm"], {"status": "changed", "changed": {"norm_fmt": ["bf16", ""]}})
        doc = json.load(open(os.path.join(self.c, "stages.json")))
        doc["stages"][0]["template"]["op_params"]["norm_fmt"] = "bf16"
        CS._write_json(os.path.join(self.c, "stages.json"), doc)
        s = CS.fit_summary(self.c)
        self.assertFalse(s["consistent"])
        self.assertTrue(any("changed after fit-params" in w for w in s["warnings"]))

    def test_knowledge_is_never_a_target(self):
        with self.assertRaises(SystemExit):
            CF.guard_path(os.path.join(KNOWLEDGE, "op_templates", "x.json"))
        with self.assertRaises(SystemExit):
            CF.fit_params(self.task, os.path.join(KNOWLEDGE, "backends"), log=self.quiet)


# fit_params.json's top-level keys at V2 (3257fa52): --all with hints off writes exactly these (U4 / U3.4: the
# new keys mode / refs_check / hints appear only with auto or --hints)
V2_KEYS = {"schema", "task", "contract", "framework", "steps", "ranks", "cap", "rule", "dry_run", "refs_sha_before",
           "plan_problems", "stages", "problems", "oracle_fingerprint", "carried", "uncovered", "changed", "written",
           "verdict", "refs_sha_after", "elapsed_s", "written_at", "check_refs_after"}


def proj_template_refs(contract, proj_ok=False):
    """norm (passes at tol 0.01 with "bf16") + proj with a synthetic rmsnorm template whose norm_fmt the
    reference reads: "bf16" scales proj's reference by 1.1 (fails), "" is right."""
    doc = json.load(open(os.path.join(contract, "stages.json")))
    doc["stages"][1]["template"] = {"op": "rmsnorm", "op_params": {"norm_fmt": "" if proj_ok else "bf16",
                                                                   "sum_fmt": ""}}
    CS._write_json(os.path.join(contract, "stages.json"), doc)
    CS._write_json(os.path.join(contract, CS.DRAFT_STAGES), doc)
    src = REFS.format(binding=BOUND, norm_body="pass", scale="1.0").replace(
        'yield r, "out", total, S.boundary(r, i, "proj")["out"]',
        'yield r, "out", total * (1.0 if _OP("proj", "norm_fmt") == "" else 1.1), S.boundary(r, i, "proj")["out"]')
    with open(os.path.join(contract, "ref_stages.py"), "w") as fh:
        fh.write(src)


@unittest.skipUnless(HAVE_TORCH, "torch")
class AutoModeTest(unittest.TestCase):
    """U4: the default (auto) fits only the template stages a covering check-refs check fails on."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.task, self.c = make_fixture(self.root)
        write_refs(self.c)
        CS._write_json(os.path.join(self.c, "draft_report.json"),
                       {"version_mismatch": [{"table": "vllm/fake", "stages": ["norm"], "fields": ["norm_fmt"]}]})
        self.quiet = lambda m: None

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_all_refs_pass_no_candidate_is_evaluated(self):
        sj = read(os.path.join(self.c, "stages.json"))
        self.assertTrue(CS.cmd_check_refs(self.task, self.c)["ok"])         # "bf16" passes at tol 0.01
        with mock.patch.object(CF.Fitter, "evaluate", side_effect=AssertionError("evaluated")) as ev, \
                mock.patch.object(CS, "cmd_check_refs", wraps=CS.cmd_check_refs) as chk:
            r = CF.fit_params(self.task, self.c, log=self.quiet)
        self.assertEqual(ev.call_count, 0)
        self.assertEqual(chk.call_count, 0)              # the current ref_check.json was read, not re-run
        self.assertEqual(r["verdict"], "PASS")
        self.assertEqual(r["mode"], "auto")
        self.assertEqual(r["refs_check"]["source"], "ref_check.json")
        self.assertEqual(r["refs_check"]["failing_stages"], [])
        rec = r["stages"]["norm"]
        self.assertEqual(rec["status"], "skipped_refs_pass")
        self.assertEqual(rec["checks"], ["norm"])
        self.assertTrue(rec["version_mismatch"] is False)          # vllm/fake is not this stage's backend
        self.assertEqual(rec["op_params"]["norm_fmt"], "bf16")
        self.assertFalse(r["written"])
        self.assertEqual(read(os.path.join(self.c, "stages.json")), sj)
        fp = json.load(open(os.path.join(self.c, CS.FIT_FILE)))
        self.assertEqual(fp["stages"]["norm"]["status"], "skipped_refs_pass")
        self.assertEqual(json.load(open(os.path.join(self.c, CS.DELTA_FILE)))["deltas"], [])
        # finish: the status and ONE warning naming the stage; never a problem
        s = CS.fit_summary(self.c)
        self.assertEqual(s["stages"]["norm"], {"status": "skipped_refs_pass", "changed": {}})
        w = [x for x in s["warnings"] if "not re-fitted" in x]
        self.assertEqual(len(w), 1, s["warnings"])
        self.assertIn("version mismatch", w[0])
        self.assertIn("old op_params pass check-refs, not re-fitted", w[0])
        self.assertIn("['norm']", w[0])
        self.assertTrue(s["consistent"])

    def test_the_warning_names_only_the_skipped_stages_tables(self):
        CS.cmd_check_refs(self.task, self.c)
        CS._write_json(os.path.join(self.c, "draft_report.json"),
                       {"version_mismatch": [{"table": "vllm/fake", "stages": ["norm"], "fields": ["norm_fmt"]},
                                             {"table": "vllm/other", "stages": ["proj"], "fields": ["x"]}]})
        CF.fit_params(self.task, self.c, log=self.quiet)
        w = [x for x in CS.fit_summary(self.c)["warnings"] if "not re-fitted" in x]
        self.assertEqual(len(w), 1, w)
        self.assertIn("version mismatch (['vllm/fake'])", w[0])
        self.assertNotIn("vllm/other", w[0])
        # a mismatch behind no skipped stage: no "version mismatch" prefix
        CS._write_json(os.path.join(self.c, "draft_report.json"),
                       {"version_mismatch": [{"table": "vllm/other", "stages": ["proj"], "fields": ["x"]}]})
        w = [x for x in CS.fit_summary(self.c)["warnings"] if "not re-fitted" in x]
        self.assertEqual(len(w), 1, w)
        self.assertTrue(w[0].startswith("old op_params pass check-refs, not re-fitted: stages ['norm']"), w[0])

    def test_a_stale_ref_check_is_rerun_first(self):
        CS.cmd_check_refs(self.task, self.c)
        doc = json.load(open(os.path.join(self.c, "stages.json")))
        doc["stages"][0]["note"] = "edited after check-refs"
        CS._write_json(os.path.join(self.c, "stages.json"), doc)
        with mock.patch.object(CF.Fitter, "evaluate", side_effect=AssertionError("evaluated")), \
                mock.patch.object(CS, "cmd_check_refs", wraps=CS.cmd_check_refs) as chk:
            r = CF.fit_params(self.task, self.c, log=self.quiet)
        self.assertEqual(chk.call_count, 1)
        self.assertIn("refs_sha differs", r["refs_check"]["source"])
        self.assertEqual(r["stages"]["norm"]["status"], "skipped_refs_pass")
        self.assertEqual(json.load(open(os.path.join(self.c, "ref_check.json")))["refs_sha"], CS.refs_sha(self.c))

    def test_one_failing_stage_only_that_stage_is_fitted(self):
        proj_template_refs(self.c)
        chk = CS.cmd_check_refs(self.task, self.c, write=False)
        self.assertEqual(sorted(n for n, x in chk["checks"].items() if not x["ok"]), ["proj"])
        seen = []
        real = CF.Fitter.fit_stage

        def spy(F, doc, sid):
            seen.append(sid)
            return real(F, doc, sid)
        with mock.patch.object(CF.Fitter, "fit_stage", spy):
            r = CF.fit_params(self.task, self.c, log=self.quiet)
        self.assertEqual(seen, ["proj"])
        self.assertEqual({s: x["status"] for s, x in r["stages"].items()},
                         {"norm": "skipped_refs_pass", "proj": "changed"})
        self.assertEqual(r["refs_check"]["failing_stages"], ["proj"])
        self.assertEqual(r["verdict"], "PASS", (r["problems"], r.get("check_refs_after")))
        self.assertTrue(r["written"])
        st = json.load(open(os.path.join(self.c, "stages.json")))["stages"]
        self.assertEqual(st[0]["template"]["op_params"]["norm_fmt"], "bf16")    # kept: it passes
        self.assertNotIn("fit", st[0]["template"])
        self.assertEqual(st[1]["template"]["op_params"]["norm_fmt"], "")
        self.assertTrue(CS.cmd_check_refs(self.task, self.c, write=False)["ok"])
        s = CS.fit_summary(self.c)
        self.assertEqual(s["stages"]["norm"]["status"], "skipped_refs_pass")
        self.assertEqual(len([x for x in s["warnings"] if "not re-fitted" in x]), 1)
        # --all on the same contract fits both (today's behaviour)
        proj_template_refs(self.c)
        seen.clear()
        with mock.patch.object(CF.Fitter, "fit_stage", spy):
            r = CF.fit_params(self.task, self.c, log=self.quiet, mode="all")
        self.assertEqual(seen, ["norm", "proj"])
        self.assertEqual({s: x["status"] for s, x in r["stages"].items()}, {"norm": "changed", "proj": "changed"})
        self.assertFalse(set(r) - V2_KEYS, set(r) - V2_KEYS)
        self.assertFalse(any("not re-fitted" in x for x in CS.fit_summary(self.c)["warnings"]))

    def test_a_skipped_stage_whose_check_reads_a_fitted_stage_is_rechecked(self):
        """proj passes with its old op_params (its check compares its norm_fmt with norm's) and is skipped; norm
        fails (tol 0.003, below the bf16 rounding) and is fitted to "": proj's check now fails, so proj is fitted too
        (else the final check-refs would fail and the run restore + FAIL)."""
        write_stages(self.c, norm_tol=0.003)
        proj_template_refs(self.c)
        src = open(os.path.join(self.c, "ref_stages.py")).read().replace(
            '_OP("proj", "norm_fmt") == ""', '_OP("proj", "norm_fmt") == _OP("norm", "norm_fmt")')
        with open(os.path.join(self.c, "ref_stages.py"), "w") as fh:
            fh.write(src)
        chk = CS.cmd_check_refs(self.task, self.c, write=False)
        self.assertEqual(sorted(n for n, x in chk["checks"].items() if not x["ok"]), ["norm"])
        seen = []
        real = CF.Fitter.fit_stage

        def spy(F, doc, sid):
            seen.append(sid)
            return real(F, doc, sid)
        with mock.patch.object(CF.Fitter, "fit_stage", spy):
            r = CF.fit_params(self.task, self.c, log=self.quiet)
        self.assertEqual(seen, ["norm", "proj"])
        self.assertEqual(r["refs_check"]["failing_stages"], ["norm"])
        self.assertEqual({s: x["status"] for s, x in r["stages"].items()}, {"norm": "changed", "proj": "changed"})
        self.assertIn("fitted_why", r["stages"]["proj"])
        self.assertEqual(r["verdict"], "PASS", (r["problems"], r.get("check_refs_after")))
        self.assertTrue(r["written"])
        st = json.load(open(os.path.join(self.c, "stages.json")))["stages"]
        self.assertEqual([st[0]["template"]["op_params"]["norm_fmt"], st[1]["template"]["op_params"]["norm_fmt"]],
                         ["", ""])
        self.assertTrue(CS.cmd_check_refs(self.task, self.c, write=False)["ok"])

    def test_a_skipped_stage_still_passing_after_the_recheck_stays_skipped(self):
        proj_template_refs(self.c)
        r = CF.fit_params(self.task, self.c, log=self.quiet)
        self.assertEqual(r["stages"]["norm"]["status"], "skipped_refs_pass")
        self.assertEqual(r["stages"]["norm"]["recheck"], {"after_changed": ["proj"], "ok": True,
                                                          "checks": {"norm": True}})

    def test_all_writes_only_the_v2_keys(self):
        r = CF.fit_params(self.task, self.c, log=self.quiet, mode="all")
        self.assertEqual(set(json.load(open(os.path.join(self.c, CS.FIT_FILE)))), V2_KEYS)
        self.assertEqual(r["stages"]["norm"]["status"], "changed")
        self.assertNotIn("hints", r["stages"]["norm"])

    def test_cli_default_is_auto_and_all_is_a_flag(self):
        CS.cmd_check_refs(self.task, self.c)
        with mock.patch.object(CF.Fitter, "evaluate", side_effect=AssertionError("evaluated")):
            rc = CS.main(["fit-params", "--task", self.task, "--contract", self.c])
        self.assertEqual(rc, 0)
        self.assertEqual(json.load(open(os.path.join(self.c, CS.FIT_FILE)))["stages"]["norm"]["status"],
                         "skipped_refs_pass")
        rc = CS.main(["fit-params", "--task", self.task, "--contract", self.c, "--all"])
        self.assertEqual(rc, 0)
        fp = json.load(open(os.path.join(self.c, CS.FIT_FILE)))
        self.assertEqual(fp["stages"]["norm"]["status"], "changed")
        self.assertNotIn("mode", fp)
        with self.assertRaises(ValueError):
            CF.fit_params(self.task, self.c, log=self.quiet, mode="off")


@unittest.skipUnless(HAVE_TORCH, "torch")
class HintsTest(unittest.TestCase):
    """U3.4: opt-in hints are extra candidates only."""

    DIGEST = "sha256:aaaa"

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.task, self.c = make_fixture(self.root)
        meta = json.load(open(os.path.join(self.task, "meta.json")))
        meta["framework"]["image_digest"] = self.DIGEST
        CS._write_json(os.path.join(self.task, "meta.json"), meta)
        write_refs(self.c)
        self.hdir = os.path.join(self.root, "hints")
        self.tinfo = {"backend": "vllm/fake", "commit": "1234567890", "rules": {}, "reasons": []}
        self.table = {"eps": 1e-6, "sum_fmt": "", "norm_fmt": "bf16", "weight_fmt": "bf16", "unit_offset": False}
        self.quiet = lambda m: None

    def tearDown(self):
        shutil.rmtree(self.root)

    def fit(self, **kw):
        kw.setdefault("mode", "all")
        with mock.patch.object(CF, "_table", return_value=(self.table, self.tinfo)):
            return CF.fit_params(self.task, self.c, log=self.quiet, **kw)

    def hint(self, digest, version, value, field="norm_fmt", op="rmsnorm"):
        fw = {"name": "vllm", "version": version, "image_digest": digest}
        path = CF.hint_path(self.hdir, fw, "vllm/fake")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        CS._write_json(path, {"schema": CF.HINT_SCHEMA, "table": "vllm/fake", "framework": fw,
                              "deltas": [{"table": "vllm/fake", "op": op, "field": field, "fitted_value": value}]})
        return path

    def outputs(self):
        return {f: read(os.path.join(self.c, f)) for f in ("stages.json", "ref_check.json")}

    def test_a_pass_writes_the_hint_and_a_later_fit_reads_it(self):
        r = self.fit(hints=self.hdir)
        self.assertEqual(r["verdict"], "PASS")
        path = os.path.join(self.hdir, "vllm", "sha256_aaaa", "vllm__fake.json")
        self.assertEqual(r["hints"]["written"], [path])
        h = json.load(open(path))
        self.assertEqual(h["schema"], CF.HINT_SCHEMA)
        self.assertEqual([(x["field"], x["fitted_value"]) for x in h["deltas"]], [("norm_fmt", "")])
        self.assertEqual(h["framework"]["image_digest"], self.DIGEST)
        # a later fit (stages.json back at "bf16") reads it: exact tier, the value with its provenance
        write_stages(self.c)
        r = self.fit(hints=self.hdir)
        rec = r["stages"]["norm"]
        self.assertEqual(r["hints"]["read"], [{"table": "vllm/fake", "path": path, "tier": "exact"}])
        self.assertIn(f"hint:{path}", rec["domain"]["norm_fmt"]["from"]['""'])
        self.assertEqual(rec["hints"], [{"key": "norm_fmt", "value": "", "from": f"hint:{path}"}])
        # the hint's vector is run as an extra seed after the search (here already evaluated by the grid)
        self.assertEqual([c["origin"] for c in rec["hint_candidates"]], ["hint", "hint norm_fmt"])
        self.assertTrue(all(c["ok"] for c in rec["hint_candidates"]))
        self.assertEqual(rec["selected"]["norm_fmt"], "")

    def test_off_is_unchanged(self):
        r0 = self.fit()
        out0 = self.outputs()
        self.assertNotIn("hints", r0)
        self.assertNotIn("hints", r0["stages"]["norm"])
        self.assertFalse(os.path.exists(self.hdir))
        write_stages(self.c)
        self.hint(self.DIGEST, "9.9.9", "bf16")            # present on disk, but hints are off
        r1 = self.fit()
        self.assertEqual(self.outputs(), out0)
        self.assertNotIn("hints", r1)
        self.assertEqual(r1["stages"]["norm"]["domain"], r0["stages"]["norm"]["domain"])

    def test_a_wrong_hint_changes_neither_verdict_nor_selection(self):
        r0 = self.fit()
        out0 = self.outputs()
        for value in ("bf16", "fp16"):              # a template value that is worse; a value outside CANDIDATES
            write_stages(self.c)
            shutil.rmtree(self.hdir, ignore_errors=True)
            path = self.hint(self.DIGEST, "9.9.9", value)
            r = self.fit(hints=self.hdir)
            rec = r["stages"]["norm"]
            self.assertEqual(r["verdict"], r0["verdict"])
            self.assertEqual(rec["selected"], r0["stages"]["norm"]["selected"])
            self.assertEqual(rec["status"], r0["stages"]["norm"]["status"])
            self.assertIn(f"hint:{path}", rec["domain"]["norm_fmt"]["from"][json.dumps(value)])
            self.assertEqual(self.outputs(), out0, value)

    def test_a_wrong_hint_changes_neither_mode_nor_selection_under_the_cap(self):
        """Hint values stay outside the swept domain and the --cap budget: with cap below the grid size (greedy)
        a failing hint ("fp16", outside CANDIDATES) leaves the mode, the evaluated count, the selection and the
        written files exactly as without hints."""
        for cap in (4, 3, 2):
            write_stages(self.c)
            shutil.rmtree(self.hdir, ignore_errors=True)
            r0 = self.fit(cap=cap)
            out0 = self.outputs()
            rec0 = r0["stages"]["norm"]
            write_stages(self.c)
            path = self.hint(self.DIGEST, "9.9.9", "fp16")
            r = self.fit(cap=cap, hints=self.hdir)
            rec = r["stages"]["norm"]
            for f in ("mode", "evaluated", "cap_hit", "selected", "status", "changed", "not_observable"):
                self.assertEqual(rec.get(f), rec0.get(f), (cap, f))
            self.assertEqual(r["verdict"], r0["verdict"], cap)
            self.assertEqual({k: v["values"] for k, v in rec["domain"].items()},
                             {k: v["values"] for k, v in rec0["domain"].items()}, cap)
            self.assertEqual(rec["domain"]["norm_fmt"]["hint_values"], ["fp16"])
            self.assertIn(f"hint:{path}", rec["domain"]["norm_fmt"]["from"]['"fp16"'])
            self.assertFalse(any(c["ok"] for c in rec["hint_candidates"]), rec["hint_candidates"])
            self.assertEqual(self.outputs(), out0, cap)

    def test_hint_seeds_hold_the_read_switches_only(self):
        """A stage holding a switch its reference never reads (out_in_fmt), no table value and no passing candidate
        (the seed falls back to the current values): the hint vectors are keyed like every other candidate, so a
        hint equal to the current value reuses the current values' evaluation."""
        write_refs(self.c, scale="1.1")
        p = os.path.join(self.c, "stages.json")
        doc = json.load(open(p))
        doc["stages"][0]["template"]["op_params"]["out_in_fmt"] = ""
        CS._write_json(p, doc)
        self.hint(self.DIGEST, "9.9.9", "bf16")              # = the current norm_fmt
        with mock.patch.object(CF, "_table", return_value=(None, self.tinfo)):
            r = CF.fit_params(self.task, self.c, log=self.quiet, mode="all", hints=self.hdir)
        rec = r["stages"]["norm"]
        self.assertEqual(rec["unbound_keys"], ["out_in_fmt"])
        self.assertEqual(rec["status"], "uncovered")
        self.assertTrue(rec["hint_candidates"])
        for c in rec["hint_candidates"]:
            self.assertEqual(sorted(c["op_params"]), sorted(rec["bound_keys"]), c)
            self.assertFalse(c["new"], c)
        self.assertEqual(rec["hint_evaluated"], 0)

    def test_the_ladder_exact_then_same_version(self):
        other = self.hint("sha256:bbbb", "9.9.9", "bf16")           # same version, another image
        self.hint("sha256:cccc", "1.0.0", "fp16")                    # another version: never read
        h = CF.load_hints(self.hdir, {"name": "vllm", "version": "9.9.9", "image_digest": self.DIGEST})
        self.assertEqual(h["read"], [{"table": "vllm/fake", "path": other, "tier": "same_version"}])
        exact = self.hint(self.DIGEST, "9.9.9", "")
        h = CF.load_hints(self.hdir, {"name": "vllm", "version": "9.9.9", "image_digest": self.DIGEST})
        self.assertEqual(h["read"], [{"table": "vllm/fake", "path": exact, "tier": "exact"}])
        h = CF.load_hints(self.hdir, {"name": "sglang", "version": "9.9.9", "image_digest": self.DIGEST})
        self.assertEqual(h["read"], [])
        # no digest recorded: only the same-version tier
        h = CF.load_hints(self.hdir, {"name": "vllm", "version": "9.9.9", "image_digest": None})
        self.assertEqual(sorted(x["tier"] for x in h["read"]), ["same_version", "same_version"])

    def test_an_unreadable_hint_dir_is_a_record(self):
        with mock.patch.object(CF, "load_hints", side_effect=PermissionError("denied")):
            r = self.fit(hints=self.hdir)
        self.assertEqual(r["verdict"], "PASS")
        self.assertEqual(r["stages"]["norm"]["selected"]["norm_fmt"], "")
        self.assertTrue(any("denied" in e for e in r["hints"]["errors"]), r["hints"])

    def test_hints_never_under_knowledge(self):
        with self.assertRaises(SystemExit):
            self.fit(hints=os.path.join(KNOWLEDGE, "hints"))


class ArTableTest(unittest.TestCase):
    """``_ar_table``: the all-reduce rounding the draft took from an all-reduce backend table (no torch)."""

    def test_sources(self):
        v, i = CF._ar_table({"backends": {"ar_round": "trunc",
                                          "ar_round_source": "backend_table sglang/sgl_tp_all_reduce"}}, "sglang")
        self.assertEqual((v, i["table"]), ("trunc", "sglang/sgl_tp_all_reduce"))
        self.assertTrue(i["commit"])
        for src in ("backend_table", "backend_table_derived"):
            v, i = CF._ar_table({"backends": {"ar_round": "rne", "ar_round_source": src}}, "vllm")
            self.assertEqual((v, i["table"]), ("rne", "vllm/tp_all_reduce"))
        for rep in (None, {}, {"backends": {"ar_round": "rne", "ar_round_source": "default_rne_unknown_backend"}},
                    {"backends": {"ar_round": "rne", "ar_round_source": "table_error:x"}}):
            v, i = CF._ar_table(rep, "vllm")
            self.assertIsNone(v)
            self.assertTrue(i["reasons"])


@unittest.skipUnless(HAVE_TORCH, "torch")
class KnowledgeUntouchedTest(unittest.TestCase):
    """fit-params in a subprocess WITHOUT PYTHONDONTWRITEBYTECODE: every file under knowledge/ (and the set of
    paths, so a new __pycache__ counts) is unchanged."""

    def test_knowledge_hashes_unchanged(self):
        root = tempfile.mkdtemp()
        try:
            task, c = make_fixture(root)
            write_refs(c)
            before = kn_hashes()
            env = {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}
            env["HIP_VISIBLE_DEVICES"] = ""
            p = subprocess.run([sys.executable, os.path.join(SCRIPTS, "contract_stage.py"), "fit-params",
                                "--task", task, "--contract", c, "--all"], env=env, capture_output=True, text=True,
                               timeout=600)
            self.assertIn("CONTRACT_FIT: PASS", p.stdout, p.stdout + p.stderr)
            self.assertEqual(kn_hashes(), before)
            self.assertEqual(json.load(open(os.path.join(c, "stages.json")))["stages"][0]["template"]["op_params"]
                             ["norm_fmt"], "")
        finally:
            shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
