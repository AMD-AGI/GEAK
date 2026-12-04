"""CPU tests of the O2 runnable draft of the routed-MoE stages (contract_ref_emit_moe) on synthetic facts and
tensors (hidden 256, 8 experts, top-2, shared intermediate 128, routed intermediate 64 per rank, TP 2): every
generated stage function equals the direct ``ref_stage_lib`` calls the backend tables' ref parameters / the
template op_params describe; any missing or disagreeing fact / table parameter keeps the stub (Gap); the numerics
are derived (exact ids, positive derived tols); the assembled file runs the mlp check over two ranks on a fake
session and, with every stage drafted, LAYER reports the reference's own router choice (router_topk) and
STAGE_IO is emitted. The recipe's ref_weights roles resolve on the layer's weight names."""

import copy
import json
import os
import shutil
import sys
import tempfile
import unittest
import unittest.mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import torch  # noqa: E402

import contract_draft as CD  # noqa: E402
import contract_ref_emit as RE  # noqa: E402
import contract_ref_emit_moe  # noqa: E402,F401  (registers the family)
import ref_stage_lib as L  # noqa: E402

H, E, K, SI, MI, TP, VOCAB, LIMIT, SCALE = 256, 8, 2, 128, 64, 2, 16, 10.0, 1.5
RECIPE_PATH = os.path.join(os.path.dirname(os.path.join(os.path.dirname(_HERE), "scripts")), "knowledge", "contract_recipes", "moe_routed.json")
P = "ffn.experts.routed_experts|"
N13, S13 = P + "w13_weight.storage.data", P + "quant_method.moe_quant_config._w1.scale.b_mx_scale.storage.data"
N2, S2 = P + "w2_weight.storage.data", P + "quant_method.moe_quant_config._w2.scale.b_mx_scale.storage.data"
GATE, TABLE, BIAS = "ffn.gate.weight", "ffn.gate.tid2eid", "ffn.gate.e_score_correction_bias"
GU, GUS = "ffn.shared_experts.gate_up_proj.weight", "ffn.shared_experts._gateup_scale"
DN, DNS = "ffn.shared_experts.down_proj.weight", "ffn.shared_experts.down_proj.weight_scale_inv"


def _t(shape, dtype):
    return {"shape": list(shape), "dtype": dtype}


def _p(name, dtype, shape="[w]", **kw):
    return dict(name=name, dtype=dtype, shape=shape, **kw)


def _stages(hashed=True):
    router_in = [_p("ln2_out", "bf16")] + ([_p("input_ids", "int32")] if hashed else [])
    return [
        {"id": "router", "tp": 1, "native_op": "router", "inputs": router_in,
         "outputs": [_p("topk_ids", "int32"), _p("topk_weights", "fp32")],
         "weights": [GATE, TABLE] if hashed else [GATE, BIAS]},
        {"id": "shared_gate_up", "tp": 1, "native_op": "shared gate_up", "inputs": [_p("ln2_out", "bf16")],
         "outputs": [_p("shared_act", "bf16")], "weights": [GU, GUS]},
        {"id": "shared_down", "tp": 1, "native_op": "shared down", "inputs": [_p("shared_act", "bf16")],
         "outputs": [_p("shared_out", "bf16")], "weights": [DN, DNS],
         "template": {"op": "linear", "backend": "vllm/fp8_block_linear", "resolve_ok": True,
                      "deploy": {"out_dtype": "bf16", "bias": False},
                      "op_params": {"weight_fmt": "fp8_e4m3fnuz", "w_preshuffle": False, "block": {"n": 128, "k": 128},
                                    "act_fmt": "fp8_e4m3fnuz", "act_group": 128, "act_eps": 1e-10,
                                    "act_scale_op": "mul_recip", "act_q_op": "mul_recip", "acc": "fp32",
                                    "epilogue": ""}}},
        {"id": "experts_ar", "tp": TP, "native_op": "experts", "allreduce": {"round": "trunc"},
         "inputs": [_p("ln2_out", "bf16"), _p("topk_ids", "int32"), _p("topk_weights", "fp32"),
                    _p("shared_out", "bf16", role="addend")],
         "outputs": [_p("mlp_out", "bf16")], "weights": [S13, S2, N13, N2]},
    ]


def _recipe_ref_weights(sid, hashed=True):
    rec = json.load(open(RECIPE_PATH))
    for st in rec["stages"]:
        if st["id"] != sid:
            continue
        when = st.get("when")
        when = [when] if isinstance(when, str) else list(when or [])
        if sid == "router" and ("has_hash_router" in when) != hashed:
            continue
        if sid == "shared_gate_up" and "shared_gate_up_repacked" not in when:
            continue
        if sid == "shared_down" and "!has_shared_expert_gate" not in when:
            continue
        if sid == "experts_ar" and "has_shared_expert" not in when:
            continue
        return CD._subst(copy.deepcopy(st.get("ref_weights") or {}), {"shared_gate_up_scale": GUS})
    raise KeyError(sid)


def _specs(hashed=True):
    nat = {"router": [["triton_unfused_mxfp4_moe", "router"]],
           "shared_gate_up": [["fp8_bpreshuffle_linear", "linear"]],
           "shared_down": [["fp8_block_linear", "linear"]],
           "experts_ar": [["triton_unfused_mxfp4_moe", "experts"], ["tp_all_reduce", "all_reduce"]]}
    return {sid: {"recipe": "moe_routed", "native": nat[sid], "ref_weights": _recipe_ref_weights(sid, hashed)}
            for sid in nat}


def _windex():
    return {GATE: [[E, H], "bfloat16", [H, 1]], TABLE: [[VOCAB, K], "int32", [K, 1]], BIAS: [[E], "float32", [1]],
            GU: [[2 * SI, H], "float8_e4m3fnuz", [H, 1]], GUS: [[2 * SI // 128, H // 128], "float32", [2, 1]],
            DN: [[H, SI], "float8_e4m3fnuz", [SI, 1]], DNS: [[H // 128, SI // 128], "float32", [1, 1]],
            N13: [[E, H // 2, 2 * MI], "uint8", [H * MI, 1, H // 2]], S13: [[E, H // 32, 2 * MI], "uint8", [1, 1, 1]],
            N2: [[E, MI // 2, H], "uint8", [1, 1, 1]], S2: [[E, MI // 32, H], "uint8", [1, 1, 1]]}


def _facts(hashed=True, **kw):
    f = {"hidden": H, "n_experts": E, "topk": K, "shared_inter": SI, "moe_inter_per_rank": MI, "tp": TP,
         "gfx": "gfx942", "env": {"VLLM_ROCM_USE_AITER": "1"}, "has_hash_router": hashed,
         "router_scoring": "sqrtsoftplus", "router_bias": not hashed, "norm_topk_prob": True,
         "moe_routed_scaling_factor": SCALE, "moe_apply_routed_scale_to_output": False, "router_logits_dtype": "fp32",
         "moe_act_limit": LIMIT, "shared_gate_up_repacked": True, "expert_parallel": False, "ar_round": "trunc",
         "weight_index": _windex(),
         "capture_args": {"ffn": [{"args": [_t([1, H], "bfloat16"), _t([1], "int32")], "kwargs": {},
                                   "out": _t([1, H], "bfloat16")}]},
         "_captured_boundary": lambda role: "ffn" if role == "mlp" else role}
    f.update(kw)
    return f


CHECKS = [{"name": "mlp", "stages": ["router", "shared_gate_up", "shared_down", "experts_ar"], "boundary": "mlp"}]


def _weights(rank, seed=0):
    g = torch.Generator().manual_seed(seed + 17 * rank)
    w = {GATE: (torch.randn(E, H, generator=g) * 0.05).to(torch.bfloat16),
         TABLE: torch.randint(0, E, (VOCAB, K), generator=g, dtype=torch.int32),
         BIAS: torch.randn(E, generator=g) * 0.1}
    gu = (torch.randn(2 * SI, H, generator=g) * 4).to(torch.float8_e4m3fnuz)
    w[GU] = L.shuffle_bpreshuffle(gu)
    w["_gu_plain"] = gu
    w[GUS] = torch.rand(2 * SI // 128, H // 128, generator=g) * 0.1 + 0.05
    w[DN] = (torch.randn(H, SI, generator=g) * 4).to(torch.float8_e4m3fnuz)
    w[DNS] = torch.rand(H // 128, SI // 128, generator=g) * 0.01 + 0.001
    w[N13] = torch.randint(0, 256, (E, H // 2, 2 * MI), generator=g, dtype=torch.uint8)
    w[S13] = torch.randint(118, 124, (E, H // 32, 2 * MI), generator=g, dtype=torch.uint8)
    w[N2] = torch.randint(0, 256, (E, MI // 2, H), generator=g, dtype=torch.uint8)
    w[S2] = torch.randint(118, 124, (E, MI // 32, H), generator=g, dtype=torch.uint8)
    return w


def _x(seed=5):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(1, H, generator=g)).to(torch.bfloat16), torch.tensor([3], dtype=torch.int32)


def _exec(code):
    ns = {"L": L, "torch": torch, "F64": torch.float64}
    exec(compile(code, "<draft>", "exec"), ns)
    return ns


def _tables(edit):
    """A copy of the vllm backend tables with ``edit(name, table)`` applied (returns the root)."""
    tmp = tempfile.mkdtemp()
    shutil.copytree(os.path.join(RE.TABLES_ROOT, "vllm"), os.path.join(tmp, "vllm"))
    for fn in os.listdir(os.path.join(tmp, "vllm")):
        path = os.path.join(tmp, "vllm", fn)
        t = json.load(open(path))
        if edit(fn[:-5], t):
            json.dump(t, open(path, "w"))
    return tmp


class Base(unittest.TestCase):
    def code(self, sid, facts=None, hashed=True, stages=None, specs=None, tables_root=RE.TABLES_ROOT):
        sts = stages or _stages(hashed)
        ctx = RE.Ctx(facts or _facts(hashed), sts, CHECKS, specs or _specs(hashed), tables_root=tables_root)
        return RE.emit_stage(ctx, sid)

    def gap(self, sid, regex=None, **kw):
        if regex:
            with self.assertRaisesRegex(RE.Gap, regex):
                self.code(sid, **kw)
        else:
            with self.assertRaises(RE.Gap):
                self.code(sid, **kw)


class RouterTest(Base):
    def test_hash_router_equals_the_direct_helper_calls(self):
        c = self.code("router")
        w, (x, ids_in) = _weights(0), _x()
        got = _exec(c.defs)["router"](x, ids_in, lambda n: w[n])
        logits = L.round_to(L.f64(x) @ L.f64(w[GATE]).t(), "fp32")
        ww, ids = L.topk_route(logits, K, scoring="sqrtsoftplus", renormalize=True, routed_scale=SCALE,
                               fixed_ids=w[TABLE][ids_in.long()])
        self.assertEqual(got[0].dtype, torch.float64)
        self.assertTrue(torch.equal(got[0], ids.to(torch.float64)))
        self.assertTrue(torch.equal(got[0].long(), w[TABLE][ids_in.long()].long()))   # ids = table[input_ids]
        self.assertTrue(torch.equal(got[1], L.round_to(ww, "fp32")))
        self.assertEqual(c.ref, "router(X[r]['ln2_out'], X[r]['input_ids'], _W(S, r))")

    def test_score_router_selects_by_biased_score_and_unbiases(self):
        c = self.code("router", hashed=False)
        w, (x, _) = _weights(0), _x()
        got = _exec(c.defs)["router"](x, lambda n: w[n])
        logits = L.round_to(L.f64(x) @ L.f64(w[GATE]).t(), "fp32")
        ww, ids = L.topk_route(logits, K, scoring="sqrtsoftplus", renormalize=True, bias=w[BIAS], routed_scale=SCALE,
                               tie="lower_id", unbias="fp32_sub", id_order="score_desc")
        self.assertTrue(torch.equal(got[0], ids.to(torch.float64)))
        self.assertTrue(torch.equal(got[1], L.round_to(ww, "fp32")))
        self.assertIn("bias=W('ffn.gate.e_score_correction_bias')", c.defs)
        self.assertNotIn("fixed_ids", c.defs)

    def test_ties_go_to_the_lower_expert_id(self):
        c = self.code("router", hashed=False)
        w = _weights(0)
        w[GATE] = torch.zeros(E, H, dtype=torch.bfloat16)          # all scores equal
        w[BIAS] = torch.zeros(E)
        got = _exec(c.defs)["router"](_x()[0], lambda n: w[n])
        self.assertEqual(got[0].tolist(), [[0.0, 1.0]])

    def test_numerics_ids_exact_weights_derived(self):
        for hashed in (True, False):
            n = self.code("router", hashed=hashed).numerics
            self.assertEqual(n["topk_ids"]["tol"], 0.0)
            self.assertEqual(n["topk_ids"]["max_abs"], 0.0)
            self.assertGreater(n["topk_weights"]["tol"], 0)
            self.assertLess(n["topk_weights"]["tol"], 1e-4)
            self.assertTrue(any("safety" in d for d in n["topk_weights"]["derivation"]))

    def test_missing_or_disagreeing_facts_keep_the_stub(self):
        cases = {
            "scoring": (_facts(router_scoring="sigmoid"), "router_scoring"),
            "logits dtype": (_facts(router_logits_dtype="bf16"), "router_logits_dtype"),
            "env": (_facts(env={}), "VLLM_ROCM_USE_AITER"),
            "hash flag": (_facts(has_hash_router=False), "has_hash_router"),
            "scale on output": (_facts(moe_apply_routed_scale_to_output=True), "moe_apply_routed_scale_to_output"),
            "no topk": (_facts(topk=None), "'topk' not recorded"),
            "no renorm fact": (_facts(norm_topk_prob=None), "'norm_topk_prob' not recorded"),
            "gate shape": (_facts(n_experts=E + 1), r"is not \[n_experts"),
            "hash with bias": (_facts(router_bias=True), "router_bias True"),
            "table width": (_facts(topk=K + 1), "hash table"),
        }
        for what, (f, regex) in cases.items():
            with self.subTest(what):
                self.gap("router", regex, facts=f)

    def test_a_table_without_ref_parameters_keeps_the_stub(self):
        for drop in ("logits_fmt", "requires_env", "hash_ids", "softplus_threshold"):
            root = _tables(lambda name, t, d=drop: name == "triton_unfused_mxfp4_moe"
                           and t["ops"]["router"]["ref"].pop(d, None) is not None)
            self.addCleanup(shutil.rmtree, root, ignore_errors=True)
            with self.subTest(drop):
                self.gap("router", drop, tables_root=root)


class SharedTest(Base):
    def test_gate_up_equals_the_direct_helper_calls(self):
        c = self.code("shared_gate_up")
        w, (x, _) = _weights(0), _x()
        got = _exec(c.defs)["shared_gate_up"](x, lambda n: w[n])
        self.assertTrue(torch.equal(L.unshuffle_bpreshuffle(w[GU]).view(torch.uint8), w["_gu_plain"].view(torch.uint8)))
        gu = L.round_to(L.fp8_block_linear(x, w["_gu_plain"], w[GUS], (128, 128), fmt="fp8_e4m3fnuz", act_group=128,
                                           scale_op="mul_recip", q_op="mul_recip", eps=1e-10), "bf16")
        act = L._gated_act(gu, act="silu", gate_up="concat", alpha=1.0, limit=LIMIT, residual=False, inner_round="bf16")
        self.assertTrue(torch.equal(got[0], L.round_to(act, "bf16")))
        self.assertGreater(float(gu.abs().max()), LIMIT)                 # the clamp is exercised
        n = c.numerics["shared_act"]
        self.assertGreater(n["tol"], 2 * 3 * 2 ** -8)                    # three bf16 store crossings
        self.assertIn("before the product", " ".join(n["derivation"]))

    def test_gate_up_gaps(self):
        self.gap("shared_gate_up", "moe_act_limit", facts=_facts(moe_act_limit=None))
        self.gap("shared_gate_up", "repacked", facts=_facts(shared_gate_up_repacked=False))
        self.gap("shared_gate_up", "gfx", facts=_facts(gfx="gfx1100"))
        wi = _windex()
        wi[GU] = [[2 * SI, H], "float8_e4m3fn", [H, 1]]
        self.gap("shared_gate_up", "weight", facts=_facts(weight_index=wi))
        root = _tables(lambda name, t: name == "fp8_bpreshuffle_linear"
                       and t["ops"]["linear"]["ref"]["epilogues"]["value"]["shared_gate_up"].pop("inner_round", None)
                       is not None)
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        self.gap("shared_gate_up", "epilogues .*'shared_gate_up'", tables_root=root)

    def test_the_epilogue_is_keyed_by_call_site_not_on_the_generic_gemm(self):
        # the linear op's own parameters stay call-site independent (other call sites read them too); the
        # gated epilogue is a per-call-site entry, and a call site without an entry keeps the stub
        ref = json.load(open(os.path.join(RE.TABLES_ROOT, "vllm", "fp8_bpreshuffle_linear.json")))["ops"]["linear"]["ref"]
        self.assertEqual([k for k in ref if k.startswith("epi_")], [])
        self.assertEqual(sorted(ref["epilogues"]["value"]), ["shared_gate_up"])
        sts = _stages()
        sts[1]["id"] = "other_gate_up"
        specs = _specs()
        specs["other_gate_up"] = specs.pop("shared_gate_up")
        ctx = RE.Ctx(_facts(), sts, CHECKS, specs)
        with self.assertRaisesRegex(RE.Gap, "epilogues .*'other_gate_up'"):
            contract_ref_emit_moe.shared_gate_up_stage(ctx, "other_gate_up")

    def test_down_equals_the_direct_helper_call(self):
        c = self.code("shared_down")
        w = _weights(0)
        a = (torch.randn(1, SI) * 3).to(torch.bfloat16)
        got = _exec(c.defs)["shared_down"](a, lambda n: w[n])
        want = L.round_to(L.fp8_block_linear(a, w[DN], w[DNS], (128, 128), fmt="fp8_e4m3fnuz", act_group=128,
                                             scale_op="mul_recip", q_op="mul_recip", eps=1e-10), "bf16")
        self.assertTrue(torch.equal(got[0], want))
        self.assertGreater(c.numerics["shared_out"]["tol"], 2 * 2 ** -8)

    def test_down_gaps(self):
        for what, (mut, regex) in {
                "no template": (lambda s: s.update(template=None), "no resolved linear template"),
                "epilogue": (lambda s: s["template"]["op_params"].update(epilogue="gelu"), "epilogue 'gelu'"),
                "preshuffled": (lambda s: s["template"]["op_params"].update(w_preshuffle=True), "preshuffle True"),
                "no act_q_op": (lambda s: s["template"]["op_params"].pop("act_q_op"), "lack .*act_q_op")}.items():
            sts = _stages()
            mut(sts[2])
            with self.subTest(what):
                self.gap("shared_down", regex, stages=sts)


class ExpertsTest(Base):
    def _direct(self, X, W):
        parts = []
        for q in sorted(X):
            w = W(q)
            y = L.moe(X[q]["ln2_out"], lambda e: L.dequant_mxfp4(w(N13), w(S13), e),
                      lambda e: L.dequant_mxfp4(w(N2), w(S2), e), X[q]["topk_weights"], X[q]["topk_ids"], act="silu",
                      act_limit=LIMIT, gate_up="concat", gu_round="bf16", act_round="bf16", out_round="bf16")
            parts.append(L.round_to(L.f64(X[q]["shared_out"]) + L.round_to(y, "bf16"), "bf16"))
        return L.round_to(L.allreduce(parts), "bf16", "trunc")

    def test_experts_ar_equals_the_direct_helper_calls_over_all_ranks(self):
        c = self.code("experts_ar")
        ws = {q: _weights(q) for q in range(TP)}
        X = {}
        for q in range(TP):
            x, _ = _x(seed=q)
            X[q] = {"ln2_out": x, "topk_ids": torch.tensor([[1, 6]], dtype=torch.int32),
                    "topk_weights": torch.tensor([[0.7, 0.8]], dtype=torch.float32),
                    "shared_out": torch.randn(1, H).to(torch.bfloat16)}
        Wr = lambda q: (lambda n: ws[q][n])  # noqa: E731
        got = _exec(c.defs)["experts_ar"](X, Wr)
        want = self._direct(X, Wr)
        self.assertEqual(len(got), 1)
        self.assertTrue(torch.equal(got[0], want))
        self.assertEqual(c.ref, "experts_ar(X, lambda q: _W(S, q))")
        self.assertIn("_experts_ar_routed", c.defs)                       # private helper prefixed by the stage id

    def test_numerics_cover_the_stores_and_the_truncating_all_reduce(self):
        n = self.code("experts_ar").numerics["mlp_out"]
        why = " ".join(n["derivation"])
        self.assertIn("truncated", why)
        self.assertIn("max over", why)
        self.assertGreater(n["tol"], 2 * 3 * 2 * 2 ** -8)                # >= the three bf16 store crossings + AR ulp

    def test_experts_gaps(self):
        sts1 = _stages()
        sts1[3]["tp"] = 1
        sts2 = _stages()
        sts2[3]["allreduce"] = {"round": "rne"}
        wi = _windex()
        wi[N13] = [[E, H // 2, MI], "uint8", [1, 1, 1]]
        cases = {"tp 1": (dict(stages=sts1, facts=_facts(tp=1)), "only the TP all-reduce"),
                 "ar round": (dict(stages=sts2), "all-reduce round 'rne' vs fact ar_round 'trunc'"),
                 "ep": (dict(facts=_facts(expert_parallel=True)), "expert_parallel"),
                 "no limit": (dict(facts=_facts(moe_act_limit=None)), "moe_act_limit"),
                 "w13 shape": (dict(facts=_facts(weight_index=wi)), "w13 "),
                 "gfx": (dict(facts=_facts(gfx="gfx950")), "no value for gfx gfx950")}
        for what, (kw, regex) in cases.items():
            with self.subTest(what):
                self.gap("experts_ar", regex, **kw)
        root = _tables(lambda name, t: name == "triton_unfused_mxfp4_moe"
                       and t["ops"]["experts"]["ref"].pop("gu_fmt", None) is not None)
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        self.gap("experts_ar", "gu_fmt", tables_root=root)


class UnvalidatedVariantTest(Base):
    """Invariant 4: a variant no gold fixture exercises keeps the stub, with the reason written in the Gap."""
    NV = "variant not validated on gold"

    @staticmethod
    def _edit(table, op, path, value):
        def edit(name, t):
            if name != table:
                return False
            d = t["ops"][op]["ref"]
            for key in path[:-1]:
                d = d[key]
            d[path[-1]] = value
            return True
        return edit

    def test_fact_and_port_variants(self):
        sts = _stages()
        sts[3]["inputs"] = sts[3]["inputs"][:3]                       # no shared-expert addend
        sts_rne = _stages()
        sts_rne[3]["allreduce"] = {"round": "rne"}
        sts_fp16 = _stages()
        sts_fp16[2]["template"]["deploy"]["out_dtype"] = "fp16"
        sts_fp16[2]["outputs"][0]["dtype"] = "fp16"
        cases = {"score router without a bias": ("router", dict(hashed=False, facts=_facts(False, router_bias=False))),
                 "no renormalisation": ("router", dict(facts=_facts(norm_topk_prob=False))),
                 "experts without an addend": ("experts_ar", dict(stages=sts)),
                 "rne all-reduce": ("experts_ar", dict(stages=sts_rne, facts=_facts(ar_round="rne"))),
                 "fp16 shared down": ("shared_down", dict(stages=sts_fp16))}
        for what, (sid, kw) in cases.items():
            with self.subTest(what):
                self.gap(sid, self.NV, **kw)

    def test_table_parameter_variants(self):
        cases = {
            "logits bf16": ("router", "triton_unfused_mxfp4_moe", "router", ["logits_fmt", "value"], "bf16",
                            dict(facts=_facts(router_logits_dtype="bf16"))),
            "sigmoid scoring": ("router", "triton_unfused_mxfp4_moe", "router", ["scoring", "value"], "sigmoid",
                                dict(facts=_facts(router_scoring="sigmoid"))),
            "gate_up out trunc": ("shared_gate_up", "fp8_bpreshuffle_linear", "linear", ["out_round", "value"],
                                  "trunc", {}),
            "shared interleaved": ("shared_gate_up", "fp8_bpreshuffle_linear", "linear",
                                   ["epilogues", "value", "shared_gate_up", "gate_up"], "interleaved", {}),
            "shared silu unrounded": ("shared_gate_up", "fp8_bpreshuffle_linear", "linear",
                                      ["epilogues", "value", "shared_gate_up", "inner_round"], "", {}),
            "experts inner bf16": ("experts_ar", "triton_unfused_mxfp4_moe", "experts", ["act_inner_round", "value"],
                                   "bf16", {}),
            "experts interleaved": ("experts_ar", "triton_unfused_mxfp4_moe", "experts", ["gate_up", "value"],
                                    "interleaved", {}),
            "experts gu fp32": ("experts_ar", "triton_unfused_mxfp4_moe", "experts", ["gu_fmt", "value"], "fp32", {}),
        }
        for what, (sid, table, op, path, value, kw) in cases.items():
            root = _tables(self._edit(table, op, path, value))
            self.addCleanup(shutil.rmtree, root, ignore_errors=True)
            with self.subTest(what):
                self.gap(sid, self.NV, tables_root=root, **kw)

    def test_the_gold_variants_stay_runnable(self):
        for hashed in (True, False):
            for sid in ("router", "shared_gate_up", "shared_down", "experts_ar"):
                self.assertTrue(self.code(sid, hashed=hashed).defs)


class RouterBoundTest(Base):
    def test_weights_bound_carries_the_score_condition_and_the_fast_math(self):
        n = self.code("router", hashed=False).numerics["topk_weights"]
        why = " ".join(n["derivation"])
        self.assertIn("sigmoid(l) / (2 softplus(l))", why)
        self.assertIn("__expf", why)
        self.assertIn("renormalised", why)
        u32 = 2.0 ** -24
        # the logit GEMM's sqrt(K) u through the condition factor M/2 (M = 20, the native's softplus switch),
        # doubled by the renormalisation, x2 safety
        self.assertGreater(n["tol"], 2 * 2 * 10 * (H ** 0.5) * u32)
        self.assertLess(n["tol"], 1e-3)

    def test_threshold_from_the_table(self):
        root = _tables(UnvalidatedVariantTest._edit("triton_unfused_mxfp4_moe", "router",
                                                    ["softplus_threshold", "value"], 40))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        lo = self.code("router", hashed=False).numerics["topk_weights"]["tol"]
        hi = self.code("router", hashed=False, tables_root=root).numerics["topk_weights"]["tol"]
        self.assertGreater(hi, 1.8 * lo)


class NearTieReportTest(Base):
    def _run(self, w, step=3):
        c = self.code("router", hashed=False)
        ns = _exec(c.defs)
        ns["REPORT"] = {}
        ns["_W"] = lambda S, r: (lambda n: w[n])
        x = _x()[0]
        out = eval(c.ref, ns, {"S": None, "i": step, "X": {0: {"ln2_out": x}}, "r": 0})
        direct = ns["router"](x, lambda n: w[n])
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(out, direct)))   # the outputs are untouched
        return ns["REPORT"]

    def test_a_near_tie_at_the_topk_boundary_is_counted_per_step(self):
        w = _weights(0)
        w[GATE] = torch.zeros(E, H, dtype=torch.bfloat16)          # every score equal: experts 1 and 2 tie for #2
        w[BIAS] = torch.tensor([1.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(self._run(w, step=3), {"router": {3: 1}})

    def test_a_clear_boundary_counts_zero(self):
        w = _weights(0)
        w[GATE] = torch.zeros(E, H, dtype=torch.bfloat16)
        w[BIAS] = torch.tensor([1.0, 0.5, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(self._run(w, step=0), {"router": {0: 0}})

    def test_hash_routing_has_no_ties(self):
        self.assertNotIn("near_ties", self.code("router").ref)


class LibTest(unittest.TestCase):
    def test_moe_gu_round_stores_the_first_gemm_output(self):
        g = torch.Generator().manual_seed(3)
        x = torch.randn(1, 32, generator=g).to(torch.bfloat16)
        w13 = [torch.randn(16, 32, generator=g) for _ in range(2)]
        w2 = [torch.randn(32, 8, generator=g) for _ in range(2)]
        wt, ids = torch.tensor([[0.25, 0.75]]), torch.tensor([[0, 1]])
        got = L.moe(x, w13, w2, wt, ids, act_limit=LIMIT, gu_round="bf16")
        want = torch.zeros(1, 32, dtype=torch.float64)
        for j in range(2):
            gu = L.round_to(L.f64(x[0]) @ L.f64(w13[j]).t(), "bf16")
            h = L._gated_act(gu, act="silu", gate_up="concat", alpha=1.0, limit=LIMIT, residual=False)
            want[0] += float(wt[0, j]) * (h @ L.f64(w2[j]).t())
        self.assertTrue(torch.allclose(got, want, rtol=0, atol=1e-12))
        self.assertFalse(torch.equal(got, L.moe(x, w13, w2, wt, ids, act_limit=LIMIT)))   # the store matters


class FakeSession:
    """contract_stage.Session's surface over synthetic tensors (TP ranks, one step)."""

    def __init__(self, ws, args, out, step_args=None, step_out=None):
        self.tp, self.ranks = TP, list(range(TP))
        self.meta = {"io": {"args": [{"name": "ln2_out", "index": 0}, {"name": "input_ids", "index": 1}]}}
        self._w, self._args, self._out = ws, args, out
        self._sargs, self._sout = step_args or args, step_out or out

    def w(self, r, name):
        return self._w[r][name]

    def boundary(self, r, i, name, call=0):
        assert name == "ffn" and call == 0
        return {"args": self._args[r], "kwargs": {}, "out": self._out[r]}

    def step(self, r, i):
        return {"args": self._sargs[r], "kwargs": {}, "out": [self._sout[r]], "boundaries": {}}

    def extra(self, r, i):
        return {}


class AssembledFileTest(unittest.TestCase):
    def _emit(self, extra_stub=True):
        sts = _stages()
        checks = list(CHECKS)
        if extra_stub:
            sts = [{"id": "attn", "tp": 1, "native_op": "attention", "inputs": [_p("x", "bf16")],
                    "outputs": [_p("attn_out", "bf16")], "weights": []}] + sts
            checks = [{"name": "self_attn", "stages": ["attn"], "boundary": "self_attn"}] + checks
        facts = {k: v for k, v in _facts().items() if not k.startswith("_")}
        facts.update(_recipes=["moe_routed"], _ref_specs=_specs(), _ref_emit_report={}, task="", layer_out_arity=1,
                     meta={"io": {"args": [{"name": "ln2_out", "index": 0}, {"name": "input_ids", "index": 1}]}},
                     layer_call_args={"args": [_t([1, H], "bfloat16"), _t([1], "int32")], "kwargs": {},
                                      "out": [_t([1, H], "bfloat16")]})
        with unittest.mock.patch.object(CD, "_captured_boundary", lambda F, role: "ffn" if role == "mlp" else role):
            text = CD.emit_stub_ref_stages(facts, sts, checks, {})
        rep = facts["_ref_emit_report"]
        stages_num = {"numerics": RE.numerics_for(sts, checks, rep.get("_codes") or {}, facts)}
        ns = _exec(text.replace("import layer_capture as LC", "LC = None").replace(
            "_STAGES = json.load(open(os.path.join(os.path.dirname(__file__), \"stages.json\")))",
            "_STAGES = " + repr(stages_num)))
        return text, rep, ns

    def _session(self, ns):
        ws = {q: _weights(q) for q in range(TP)}
        args = {}
        for q in range(TP):
            x, ids = _x(seed=11)               # replicated block input
            args[q] = [x, ids]
        refs, _ = ns["_chain"](FakeSession(ws, args, {q: None for q in range(TP)}), 0,
                               ["router", "shared_gate_up", "shared_down", "experts_ar"],
                               {q: {"ln2_out": args[q][0], "input_ids": args[q][1]} for q in range(TP)})
        out = {q: refs[q]["mlp_out"].to(torch.bfloat16) for q in range(TP)}
        return FakeSession(ws, args, out), refs

    def test_mlp_check_runs_over_the_ranks_and_attn_stays_a_stub(self):
        text, rep, ns = self._emit()
        self.assertEqual(rep["runnable"], ["router", "shared_gate_up", "shared_down", "experts_ar"])
        self.assertEqual(rep["checks"]["mlp"], "runnable")
        self.assertIn("attn", rep["stubs"])
        self.assertNotIn("STAGE_IO", ns)
        self.assertGreater(ns["CHECKS"]["mlp"]["numerics"]["tol"], 0.05)
        S, refs = self._session(ns)
        got = ns["_check_mlp"](S, 0)
        self.assertEqual([(g[0], g[1]) for g in got], [(0, "mlp_out"), (1, "mlp_out")])
        for r, _, ref, cap in got:
            self.assertLess(L.max_rel_err(cap, ref), 1e-6)
        self.assertTrue(torch.equal(refs[0]["mlp_out"], refs[1]["mlp_out"]))   # one all-reduced value on every rank

    def test_layer_reports_the_references_own_router_choice_and_stage_io_is_emitted(self):
        text, rep, ns = self._emit(extra_stub=False)
        self.assertEqual(rep["layer"], "runnable")
        self.assertIn("STAGE_IO", ns)
        S, refs = self._session(ns)
        items = ns["LAYER"](S, 0)
        topk = [it for it in items if it[1] == "router_topk"]
        self.assertEqual(len(topk), 1)
        ws = S._w[0]
        self.assertTrue(torch.equal(topk[0][2], ws[TABLE][S._args[0][1].long()].long()))
        self.assertTrue(torch.equal(topk[0][2], refs[0]["topk_ids"].round().long()))
        with self.assertRaises(NotImplementedError):
            ns["STAGE_IO"]["router"]["native"](None, None, None)
        inp = ns["STAGE_IO"]["experts_ar"]["inputs"](S, 0, 1)
        self.assertEqual(sorted(inp), ["ln2_out", "shared_out", "topk_ids", "topk_weights"])
        self.assertEqual(inp["topk_ids"].dtype, torch.int32)

    def test_recipe_roles_resolve_on_the_layer_weight_names(self):
        for hashed in (True, False):
            ctx = RE.Ctx(_facts(hashed), _stages(hashed), CHECKS, _specs(hashed))
            got = {sid: {k: contract_ref_emit_moe._weight(ctx, sid, k) for k in _specs(hashed)[sid]["ref_weights"]}
                   for sid in ("router", "shared_gate_up", "shared_down", "experts_ar")}
            self.assertEqual(got["router"], {"gate": GATE, "table": TABLE} if hashed else {"gate": GATE, "bias": BIAS})
            self.assertEqual(got["shared_gate_up"], {"weight": GU, "scale": GUS})
            self.assertEqual(got["shared_down"], {"weight": DN, "scale": DNS})
            self.assertEqual(got["experts_ar"], {"w13": N13, "w13_scale": S13, "w2": N2, "w2_scale": S2})


if __name__ == "__main__":
    unittest.main()
