"""W8 (U3): fit-params over the hc_stream order switches on a synthetic TP1 layer (torch, CPU).

One template stage ``hc`` (op hc_stream) whose reference is the drafted form (``L.hc_post`` / ``L.hc_pre`` with
literal roundings, no ``_OP`` reads): the order switches bind through stages.json alone. The capture is computed
with a given fp32 order; the Contract states ``post_order: ""`` / ``collapse_order: ""`` (not modelled, the float64
reference). fit-params (``--all``) must select the capture's order (bit-exact) at the unchanged tol; a Contract
without the keys keeps today's key set (the switches are not candidates there).
"""

import json
import os
import shutil
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, SCRIPTS)
sys.dont_write_bytecode = True

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

import contract_fit as CF  # noqa: E402
import contract_stage as CS  # noqa: E402

N, H, ROWS, STEPS = 4, 64, 2, 3
OUTS = ("new", "post", "comb", "row")

REFS = '''
import json
import os
import ref_stage_lib as L

_STAGES = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stages.json")))


def hc(x, residual, post_mix, res_mix, W):
    new = L.hc_post(x, residual, post_mix, res_mix, out_fmt='bf16', round_mode='trunc')
    mix = L.hc_post(x, residual, post_mix, res_mix, out_fmt=None)  # the unrounded fp32 streams the mixes read
    post, comb, row = L.hc_pre(new, W('hc.fn'), W('hc.scale'), W('hc.base'), rms_eps=1e-06, pre_eps=1e-06, sinkhorn_eps=1e-06, post_mult=2.0, iters=3, norm_weight=W('norm.weight'), norm_eps=1e-06, norm_var='exact', collapse_fmt='bf16', out_fmt='bf16', round_mode='trunc', mix_stream=mix)
    return new, post, comb, row


def _hc(S, i):
    for r in S.ranks:
        b = S.boundary(r, i, "hc")
        got = hc(*b["args"][:4], lambda n: S.w(r, n))
        for name, ref, cap in zip(("new", "post", "comb", "row"), got, b["out"]):
            yield r, name, ref, cap


def _layer(S, i):
    for r in S.ranks:
        st = S.step(r, i)
        got = hc(*st["args"][:4], lambda n: S.w(r, n))
        yield r, "out", got[3], st["out"]


CHECKS = {"hc": {"stages": ["hc"], "run": _hc}}
LAYER = _layer
STAGE_IO = {
    "hc": {"inputs": lambda S, i, r: dict(zip(("x", "residual", "post_mix", "res_mix"), S.boundary(r, i, "hc")["args"][:4])),
           "ref": lambda S, i, X, r: hc(X[r]["x"], X[r]["residual"], X[r]["post_mix"], X[r]["res_mix"],
                                        lambda n: S.w(r, n)),
           "native": lambda layer, x, residual, post_mix, res_mix: layer.hc(x, residual, post_mix, res_mix)},
}
'''


def _op_params(**extra):
    op = {"rms_eps": 1e-6, "pre_eps": 1e-6, "sinkhorn_eps": 1e-6, "post_mult": 2.0, "sinkhorn_iters": 3,
          "store_round": "trunc", "mix_from": "unrounded", "mix_weight_fmt": "fp32", "mix_weight_strides": [N * H, 1],
          "fused_norm": True, "norm_eps": 1e-6, "norm_var": "exact", "norm_fmt": "", "norm_weight_fmt": "bf16"}
    op.update(extra)
    return op


def _stage(op_params):
    rows = "w"
    return {"id": "hc", "note": "the stream mix",
            "numerics": {"new": {"tol": 0.05}, "post": {"tol": 0.05}, "comb": {"tol": 0.05}, "row": {"tol": 0.05}},
            "inputs": [{"name": "x", "shape": f"[{rows}, {H}]", "dtype": "bf16"},
                       {"name": "residual", "shape": f"[{rows}, {N}, {H}]", "dtype": "bf16"},
                       {"name": "post_mix", "shape": f"[{rows}, {N}, 1]", "dtype": "fp32"},
                       {"name": "res_mix", "shape": f"[{rows}, {N}, {N}]", "dtype": "fp32"}],
            "outputs": [{"name": "new", "shape": f"[{rows}, {N}, {H}]", "dtype": "bf16"},
                        {"name": "post", "shape": f"[{rows}, {N}, 1]", "dtype": "fp32"},
                        {"name": "comb", "shape": f"[{rows}, {N}, {N}]", "dtype": "fp32"},
                        {"name": "row", "shape": f"[{rows}, {H}]", "dtype": "bf16"}],
            "weights": ["hc.fn", "hc.base", "hc.scale", "norm.weight"],
            "template": {"op": "hc_stream", "op_params": op_params}}


def make_fixture(root, porder, corder, op_params):
    """(task, contract): one hc_stream stage captured with the fp32 orders ``porder`` / ``corder``.

    The inputs make the collapse order observable at bf16 (on random data an fp32-ulp difference flips a bf16 store
    about once in 2^16 elements): fn rows / base of pre 0 and pre 1 are equal (pre_0 == pre_1), comb column 1 and
    post 1 are the negatives of column 0 / post 0 (stream 1 == -stream 0, in every order and both roundings), and
    streams 2, 3 are small -- so pre_0 s_0 + pre_1 s_1 cancels and what is left is the order's own rounding of the
    two products (fma_seq: -err, aiter_dpp4: +err, float64: 0) next to the small streams' terms."""
    import ref_stage_lib as L
    task = os.path.join(root, "layers", "t_task")
    contract = os.path.join(root, "contracts", "k")
    os.makedirs(contract)
    g = torch.Generator().manual_seed(1)
    m = 2 * N + N * N
    fn, base = 0.05 * torch.randn(m, N * H, generator=g), torch.randn(m, generator=g)
    fn[1], base[1] = fn[0], base[0]
    w = {"hc.fn": fn, "hc.scale": torch.tensor([0.1, 0.08, 0.25]),
         "hc.base": base, "norm.weight": (1 + 0.1 * torch.randn(H, generator=g)).to(torch.bfloat16)}
    steps = []
    for _ in range(STEPS):
        x = (4 * torch.randn(ROWS, H, generator=g)).to(torch.bfloat16)
        res = (64 * torch.randn(ROWS, N, H, generator=g)).to(torch.bfloat16)
        post = (2 * torch.rand(ROWS, N, 1, generator=g)).to(torch.float32)
        comb = torch.rand(ROWS, N, N, generator=g).to(torch.float32)
        comb[:, :, 1], post[:, 1] = -comb[:, :, 0], -post[:, 0]
        comb[:, :, 2:], post[:, 2:] = comb[:, :, 2:] * 2 ** -16, post[:, 2:] * 2 ** -16
        new = L.hc_post(x, res, post, comb, out_fmt="bf16", round_mode="trunc", post_order=porder)
        mix = L.hc_post(x, res, post, comb, out_fmt=None, post_order=porder)
        p, c, row = L.hc_pre(new, w["hc.fn"], w["hc.scale"], w["hc.base"], rms_eps=1e-6, pre_eps=1e-6,
                             sinkhorn_eps=1e-6, post_mult=2.0, iters=3, norm_weight=w["norm.weight"], norm_eps=1e-6,
                             norm_var="exact", collapse_fmt="bf16", out_fmt="bf16", round_mode="trunc",
                             mix_stream=mix, collapse_order=corder)
        out = (new.to(torch.bfloat16), p.to(torch.float32), c.to(torch.float32), row.to(torch.bfloat16))
        args = [x, res, post, comb]
        steps.append({"args": [a.clone() for a in args], "kwargs": {}, "out": out[3].clone(), "extra": {},
                      "boundaries": {"hc": [{"args": [a.clone() for a in args], "kwargs": {},
                                             "out": tuple(o.clone() for o in out)}]}})
    for d in ("reference_io", "layer_weights"):
        os.makedirs(os.path.join(task, d))
    torch.save({"layer": "m:L", "boundaries": ["hc"], "steps": steps}, os.path.join(task, "reference_io", "rank0.pt"))
    torch.save({"params": w, "buffers": {}, "attrs": {}, "deep": {}},
               os.path.join(task, "layer_weights", "rank0.pt"))
    CS._write_json(os.path.join(task, "meta.json"), {
        "tp": 1, "tol": 0.05, "framework": {"name": "vllm", "version": "9.9.9", "src_commit": "abcdef1234567"},
        "numerics": {"baseline_noise": {"max_rel_err": 0.0}}})
    doc = {"numerics": {"layer_derived": 0.05}, "stages": [_stage(op_params)]}
    CS._write_json(os.path.join(contract, "stages.json"), doc)
    CS._write_json(os.path.join(contract, CS.DRAFT_STAGES), doc)
    with open(os.path.join(contract, "ref_stages.py"), "w") as fh:
        fh.write(REFS)
    return task, contract


@unittest.skipUnless(HAVE_TORCH, "torch")
class FitHcOrderTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.root)

    def fit(self, task, c):
        return CF.fit_params(task, c, log=lambda m: None, mode="all")

    def test_fit_selects_the_aiter_orders_bit_exact(self):
        task, c = make_fixture(self.root, "s0_first", "aiter_dpp4", _op_params(post_order="", collapse_order=""))
        ref_before = open(os.path.join(c, "ref_stages.py")).read()
        r = self.fit(task, c)
        self.assertEqual(r["verdict"], "PASS", r["problems"])
        rec = r["stages"]["hc"]
        self.assertIn("post_order", rec["candidate_keys"])
        self.assertIn("collapse_order", rec["candidate_keys"])
        self.assertIn("post_order", rec["bound_keys"])
        self.assertIn("collapse_order", rec["bound_keys"])
        self.assertEqual(rec["status"], "changed")
        self.assertEqual(rec["selected"]["post_order"], "s0_first")
        self.assertEqual(rec["selected"]["collapse_order"], "aiter_dpp4")
        self.assertTrue(rec["selected_result"].get("bit_exact"), rec["selected_result"])
        # the baseline (float64, orders not modelled) is not bit-exact: tighter, at the same tol
        base = rec["baseline_result"]
        self.assertFalse(base.get("bit_exact"))
        # each switch alone is not enough: both are observable on this capture
        for cand in rec["candidates"]:
            vec = cand.get("op_params") or {}
            if (vec.get("post_order"), vec.get("collapse_order")) != ("s0_first", "aiter_dpp4"):
                self.assertFalse(cand.get("bit_exact"), cand)
        self.assertGreater(base["checks"]["hc"]["max_err"], rec["selected_result"]["checks"]["hc"]["max_err"])
        st = json.load(open(os.path.join(c, "stages.json")))["stages"][0]
        self.assertEqual((st["template"]["op_params"]["post_order"], st["template"]["op_params"]["collapse_order"]),
                         ("s0_first", "aiter_dpp4"))
        self.assertEqual(st["numerics"]["row"], {"tol": 0.05})           # tol never edited
        self.assertEqual(open(os.path.join(c, "ref_stages.py")).read(), ref_before)
        chk = json.load(open(os.path.join(c, "ref_check.json")))
        self.assertTrue(chk["ok"], chk["problems"])
        # check-refs' own error on the fitted Contract is the selected candidate's (the fp32 outputs keep the capture's
        # fp32 rounding against the float64 mixes: not 0, but every bf16 store matches)
        self.assertAlmostEqual(chk["checks"]["hc"]["max_err"], rec["selected_result"]["checks"]["hc"]["max_err"],
                               delta=1e-15)
        self.assertLess(chk["checks"]["hc"]["max_err"], base["checks"]["hc"]["max_err"])

    def test_fit_selects_the_template_v1_orders_when_the_capture_uses_them(self):
        task, c = make_fixture(self.root, "x_first", "fma_seq", _op_params(post_order="", collapse_order=""))
        r = self.fit(task, c)
        self.assertEqual(r["verdict"], "PASS", r["problems"])
        rec = r["stages"]["hc"]
        self.assertEqual((rec["selected"]["post_order"], rec["selected"]["collapse_order"]), ("x_first", "fma_seq"))
        self.assertTrue(rec["selected_result"].get("bit_exact"), rec["selected_result"])

    def test_without_the_keys_nothing_new_is_a_candidate(self):
        task, c = make_fixture(self.root, "s0_first", "aiter_dpp4", _op_params())
        st = json.load(open(os.path.join(c, "stages.json")))["stages"][0]
        keys = CS.stage_switch_keys(st, CS.template_candidates("hc_stream"))
        self.assertEqual(keys, ["store_round", "mix_from", "norm_var", "norm_fmt"])
        r = self.fit(task, c)
        rec = r["stages"]["hc"]
        self.assertNotIn("post_order", rec["candidate_keys"])
        self.assertNotIn("collapse_order", rec["candidate_keys"])
        self.assertNotIn("post_order", json.load(open(os.path.join(c, "stages.json")))["stages"][0]["template"]["op_params"])


if __name__ == "__main__":
    unittest.main()
