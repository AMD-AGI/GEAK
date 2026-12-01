"""CPU tests (V6 / V11 integration): the Contract draft's qk_rope stage of a layer with per-head q / k RMSNorm
weights (rope_kv pre_norm 'rms_per_head', V6), a NoPE layer (rope_kv rotary_dim 0, no positions), and the
decode_attention output-gate inputs (V11: o_gate_in_stage from the stage's gate port, gate_compiled from the
golden compile state and the model source's compile scope). Every table input either resolves from Freeze
facts through deploy_map.json or is reported missing / out of scope (never defaulted)."""

import json
import os
import shutil
import sys
import tempfile
import unittest
from copy import deepcopy
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))
sys.path.insert(0, _HERE)

import backend_table as BT  # noqa: E402
import contract_aliases as CA  # noqa: E402
import contract_draft as CD  # noqa: E402
import model_source as MS  # noqa: E402
import stage_templates as ST  # noqa: E402
from test_contract_draft import _rowmajor, _synthetic  # noqa: E402

META = {"gfx": "gfx942", "framework": {"name": "vllm"}}
HD = 128
ATTN_TABLES = ("TRITON_ATTN_DIFFKV", "ROCM_ATTN", "ROCM_AITER_UNIFIED_ATTN")
QN, KN = "self_attn.q_norm.weight", "self_attn.k_norm.weight"
NOT_GIVEN = ("the q / k norm is in this stage but its eps (qk_norm_eps), weight format (qk_norm_weight) or the "
             "golden process's rms_norm IR priority (qk_norm_priority) is not given: these decide the norm's "
             "numerics and are never guessed")


def _with_index(f, extra):
    for n, e in extra.items():
        e = list(e) + ([_rowmajor(e[0])] if len(e) == 2 else [])
        f["params"][n] = e
        f["weight_index"][n] = e
    f["all_names"] = list(f["weight_index"])
    f["weight_strides"] = {n: e[2] for n, e in f["weight_index"].items()}
    f["stride_source"] = {n: "index" for n in f["weight_index"]}
    return f


def _qk(kind="dense_bf16", dtype="bfloat16", facts=True, **over):
    """A dense layer with Qwen3-like per-head q_norm / k_norm weights ([head_dim]) and, with ``facts``, the norm
    facts collect_facts records for it (eps, the weights' format, the captured IR rms_norm priority)."""
    f = _with_index(_synthetic(kind), {QN: [[HD], dtype], KN: [[HD], dtype]})
    f.update(has_qk_norm_weights=True, qk_norm_weights=[QN, KN], qk_norm_weightless=False)
    if facts:
        f.update(qk_norm_eps=1e-6, qk_norm_weight_fmt=CD._fmt_name(dtype),
                 ir_op_priority={"rms_norm": ["vllm_c", "native"], "fused_add_rms_norm": ["vllm_c", "native"]})
    f.update(over)
    return f


def _stage(stages, sid):
    return next(s for s in stages if s["id"] == sid)


def _note(report, sid):
    return next((n for n in report["resolve_notes"] if n["stage"] == sid), None)


def _ospec(st, width=1, widths=(1, 2)):
    """The op_spec.json part params.derive reads, from a drafted stage (``w`` -> the width)."""
    sub = lambda xs: [dict(x, shape=x["shape"].replace("w", str(width))) for x in xs]  # noqa: E731
    return {"stage": st["id"], "inputs": sub(st["inputs"]), "outputs": sub(st["outputs"]),
            "weights": st["weights"], "widths": list(widths), "dtype": "bf16", "regime": "decode"}


def _match(st):
    """stage_templates.match on the drafted stage: the table resolves the deploy again (as dry_match does)."""
    req = {k: v for k, v in st["template"].items() if k in ("op", "backend", "deploy")}
    return ST.match(dict(st, template=req), _ospec(st), META)


class QKNormDraftTest(unittest.TestCase):
    """V6: a layer with q_norm / k_norm weights drafts qk_rope with those weights and rope_kv pre_norm."""

    def test_qk_rope_lists_the_norm_weights_and_resolves_pre_norm(self):
        stages, _, report = CD.build_stages(_qk())
        q = _stage(stages, "qk_rope")
        self.assertEqual(q["weights"], ["self_attn.rotary_emb.cos_sin_cache", QN, KN])
        self.assertEqual([x["name"] for x in q["inputs"]], ["qkv", "positions"])
        t = q["template"]
        self.assertTrue(t["resolve_ok"], report["resolve_notes"])
        self.assertEqual({k: t["deploy"][k] for k in ("qk_norm", "qk_norm_eps", "qk_norm_weight", "qk_norm_priority")},
                         {"qk_norm": True, "qk_norm_eps": 1e-6, "qk_norm_weight": "bf16",
                          "qk_norm_priority": ["vllm_c", "native"]})
        self.assertEqual(t["deploy_sources"]["qk_norm"], "expr")
        self.assertEqual({k: v for k, v in t["op_params"].items() if k.startswith("pre_norm")},
                         {"pre_norm": "rms_per_head", "pre_norm_eps": 1e-6, "pre_norm_weight": "bf16",
                          "pre_norm_fmt": "", "pre_norm_round": "bf16"})
        # the synthetic golden does not record the fusion passes: left to the tables' defaults (off)
        self.assertNotIn("qk_norm_rope_fusion", t["deploy"])
        m = _match(q)
        self.assertTrue(m["ok"], m["reasons"])
        self.assertEqual((m["params"]["PRE_NORM"], m["params"]["Q_NORM_PATH"], m["params"]["K_NORM_PATH"]),
                         ("rms_per_head", QN, KN))

    def test_the_native_provider_rounds_before_the_weight(self):
        f = _qk(ir_op_priority={"rms_norm": ["native"]})
        t = _stage(CD.build_stages(f)[0], "qk_rope")["template"]
        self.assertEqual(t["op_params"]["pre_norm_fmt"], "bf16")
        # fp32 weights: one rounding at the output whatever the provider
        t = _stage(CD.build_stages(_qk(dtype="float32", ir_op_priority={"rms_norm": ["native"]}))[0],
                   "qk_rope")["template"]
        self.assertEqual((t["op_params"]["pre_norm_weight"], t["op_params"]["pre_norm_fmt"]), ("fp32", ""))
        self.assertTrue(_match(_stage(CD.build_stages(_qk(dtype="float32"))[0], "qk_rope"))["ok"])

    def test_without_the_norm_facts_it_is_out_of_scope_not_guessed(self):
        stages, _, report = CD.build_stages(_qk(facts=False))
        q = _stage(stages, "qk_rope")
        t = q["template"]
        self.assertFalse(t["resolve_ok"])
        self.assertIs(t["deploy"]["qk_norm"], True)
        for k in ("qk_norm_eps", "qk_norm_weight", "qk_norm_priority"):
            self.assertNotIn(k, t["deploy"])
        n = _note(report, "qk_rope")
        self.assertEqual(n["missing"], [])
        self.assertEqual(n["out_of_scope"], [NOT_GIVEN])
        # the stage still lists the weights, so a Contract that drops the request cannot drop the norm silently
        self.assertFalse(_match(q)["ok"])

    def test_one_missing_fact_alone_is_out_of_scope(self):
        for k in ("qk_norm_eps", "qk_norm_weight_fmt"):
            with self.subTest(fact=k):
                f = _qk(**{k: None})
                stages, _, report = CD.build_stages(f)
                self.assertEqual(_note(report, "qk_rope")["out_of_scope"], [NOT_GIVEN])
        f = _qk(ir_op_priority=None)
        self.assertEqual(_note(CD.build_stages(f)[2], "qk_rope")["out_of_scope"], [NOT_GIVEN])

    def test_a_one_sided_norm_is_not_decided_and_derive_refuses_it(self):
        f = _with_index(_synthetic("dense_bf16"), {QN: [[HD], "bfloat16"]})
        f.update(has_qk_norm_weights=True, qk_norm_weights=None, qk_norm_weightless=False)
        stages, _, report = CD.build_stages(f)
        q = _stage(stages, "qk_rope")
        self.assertNotIn("qk_norm", q["template"]["deploy"])
        self.assertEqual(q["template"]["op_params"]["pre_norm"], "")
        m = _match(q)
        self.assertFalse(m["ok"])

    def test_compile_passes_that_fuse_the_norm_are_out_of_scope(self):
        f = _qk()
        f["golden"] = dict(f["golden"], qk_norm_rope_fusion=True)
        n = _note(CD.build_stages(f)[2], "qk_rope")
        self.assertTrue(any("QKNormRoPEFusionPass" in w for w in n["out_of_scope"]), n)
        f = _qk(attn_backend="ROCM_ATTN", attn_backend_path="vllm/ROCM_ATTN")
        f["golden"] = dict(f["golden"], fuse_qk_norm_rope_kvcache=True, fuse_rope_kvcache=False)
        stages, _, report = CD.build_stages(f)
        t = _stage(stages, "qk_rope")["template"]
        self.assertEqual((t["deploy"]["fuse_qk_norm_rope_kvcache"], t["deploy"]["fuse_rope_kvcache"]), (True, False))
        self.assertTrue(any("fused rope + cache" in w for w in _note(report, "qk_rope")["out_of_scope"]))
        # the attention stage reads the same pass: the cache write moves to the fused rope kernel
        a = _stage(stages, "attn")["template"]
        self.assertIs(a["deploy"]["fuse_qk_norm_rope_kvcache"], True)
        self.assertEqual(a["op_params"]["kv_write"], "none")

    def test_every_attention_table_resolves_the_norm(self):
        for table in ATTN_TABLES:
            with self.subTest(table=table):
                f = _qk(attn_backend=table, attn_backend_path=f"vllm/{table}")
                t = _stage(CD.build_stages(f)[0], "qk_rope")["template"]
                self.assertEqual(t["op_params"]["pre_norm"], "rms_per_head")
                self.assertEqual(t["op_params"]["pre_norm_eps"], 1e-6)
                self.assertTrue(t["resolve_ok"], t["deploy"])

    def test_a_weightless_norm_from_the_model_source(self):
        f = _synthetic("dense_bf16")
        f.update(has_qk_norm_weights=False, qk_norm_weights=[], qk_norm_weightless=True, qk_norm_eps=1e-5,
                 qk_norm_weight_fmt="", ir_op_priority={"rms_norm": ["vllm_c", "native"]})
        q = _stage(CD.build_stages(f)[0], "qk_rope")
        self.assertEqual(q["weights"], ["self_attn.rotary_emb.cos_sin_cache"])
        t = q["template"]
        self.assertTrue(t["resolve_ok"])
        self.assertEqual((t["op_params"]["pre_norm"], t["op_params"]["pre_norm_weight"], t["op_params"]["pre_norm_fmt"]),
                         ("rms_per_head", "", ""))
        m = _match(q)
        self.assertTrue(m["ok"], m["reasons"])
        self.assertEqual(m["params"]["PRE_NORM_W"], "")

    def test_the_draft_reference_takes_the_norm_weights(self):
        f = _qk()
        stages, checks, _ = CD.build_stages(f)
        text = CD.emit_ref_stages(f, stages, checks)
        self.assertIn("def qk_rope(qkv, positions=None, cos_sin_cache=None, q_norm_w=None, k_norm_w=None):", text)
        self.assertIn(f"_w(S, r, {QN!r}), _w(S, r, {KN!r})", text)
        compile(text, "ref_stages.py", "exec")


class NoPETest(unittest.TestCase):
    """V6: a layer with no rotary module drafts qk_rope without positions or a cos / sin table: rotary_dim 0."""

    def _nope(self, **over):
        f = _synthetic("dense_bf16")
        f.update(is_nope=True, rotary_dim_or_none=0, rotary_dim=0)
        f.update(over)
        return f

    def test_nope_stage_has_no_positions_and_derives(self):
        stages, checks, report = CD.build_stages(self._nope())
        q = _stage(stages, "qk_rope")
        self.assertEqual([x["name"] for x in q["inputs"]], ["qkv"])
        self.assertEqual(q["weights"], [])
        t = q["template"]
        self.assertTrue(t["resolve_ok"], report["resolve_notes"])
        self.assertEqual((t["deploy"]["rotary_dim"], t["op_params"]["rotary_dim"]), (0, 0))
        m = _match(q)
        self.assertTrue(m["ok"], m["reasons"])
        text = CD.emit_ref_stages(self._nope(), stages, checks)
        self.assertIn("q_rot, k_rot = q, k  # NoPE", text)
        compile(text, "ref_stages.py", "exec")

    def test_nope_with_a_qk_norm(self):
        f = _qk(is_nope=True, rotary_dim_or_none=0, rotary_dim=0)
        q = _stage(CD.build_stages(f)[0], "qk_rope")
        self.assertEqual(q["weights"], [QN, KN])
        self.assertEqual([x["name"] for x in q["inputs"]], ["qkv"])
        self.assertEqual((q["template"]["op_params"]["rotary_dim"], q["template"]["op_params"]["pre_norm"]),
                         (0, "rms_per_head"))
        m = _match(q)
        self.assertTrue(m["ok"], m["reasons"])

    def test_an_unknown_rotary_dim_stays_missing(self):
        # no rotary buffer and no NoPE evidence: rotary_dim is not recorded (never 0 by default)
        f = _synthetic("dense_bf16")
        f.update(is_nope=None, rotary_dim_or_none=None)
        stages, _, report = CD.build_stages(f)
        self.assertIn("positions", [x["name"] for x in _stage(stages, "qk_rope")["inputs"]])
        self.assertIn("rotary_dim", _note(report, "qk_rope")["missing"])


class OGateTest(unittest.TestCase):
    """V11: o_gate_in_stage follows the attention stage's gate port; its form is the recipe's / Contract's cut."""

    def _attn(self, f, gate=None, deploy=None, table="TRITON_ATTN_DIFFKV"):
        f = dict(f, attn_backend=table, attn_backend_path=f"vllm/{table}")
        a = deepcopy(_stage(CD.build_stages(f)[0], "attn"))
        if gate:
            a["inputs"].append({"name": gate, "shape": f"[w,{f['nh'] * f['vhd']}]", "dtype": "bf16",
                                "layout": "row", "rank": "sharded"})
        a["template"] = dict({"op": "decode_attention", "backend": f"vllm/{table}"},
                             **({"deploy": deploy} if deploy else {}))
        report = {}
        t = CD._fill_template(a, f, report)
        return a, t, report

    def test_no_gate_port_is_off(self):
        for table in ATTN_TABLES:
            with self.subTest(table=table):
                _, t, _ = self._attn(_synthetic("dense_bf16"), table=table)
                self.assertEqual(t["deploy"]["o_gate_in_stage"], "")
                self.assertEqual((t["op_params"]["o_gate"], t["op_params"]["o_gate_fmt"], t["op_params"]["o_norm"]),
                                 ("", "", ""))
                self.assertNotIn("o_norm_eps", t["deploy"])

    def test_a_gate_port_without_the_form_is_missing(self):
        for name in CA.O_GATE_PORT_NAMES:
            with self.subTest(port=name):
                _, t, report = self._attn(_synthetic("dense_bf16"), gate=name)
                self.assertFalse(t["resolve_ok"])
                self.assertEqual(report["resolve_notes"][0]["missing"], ["o_gate_in_stage"])
                self.assertIn("never read from a model name",
                              report["resolve_notes"][0]["missing_how"]["o_gate_in_stage"]["why"])

    def test_sigmoid_gate_eager_and_compiled(self):
        f = _synthetic("dense_bf16")
        a, t, _ = self._attn(f, gate="gate", deploy={"o_gate_in_stage": "sigmoid"})
        self.assertTrue(t["resolve_ok"], t)
        self.assertIs(t["deploy"]["gate_compiled"], False)          # an eager golden
        self.assertEqual((t["op_params"]["o_gate"], t["op_params"]["o_gate_fmt"]), ("sigmoid", "bf16"))
        m = ST.match(dict(a, template={k: v for k, v in t.items() if k in ("op", "backend", "deploy")}),
                     _ospec(a), META)
        self.assertTrue(m["ok"], m["reasons"])
        # compiled golden: the model source's compile scope decides
        for scope, want in (("compiled", ""), ("ignored", "bf16"), ("not_compiled", "bf16")):
            with self.subTest(scope=scope):
                g = dict(f, model_compile_scope=scope, golden=dict(f["golden"], inductor=True))
                _, t, _ = self._attn(g, gate="gate", deploy={"o_gate_in_stage": "sigmoid"})
                self.assertTrue(t["resolve_ok"], t)
                self.assertEqual(t["op_params"]["o_gate_fmt"], want)
        # emulate_precision_casts keeps the eager rounding under Inductor
        g = dict(f, model_compile_scope="compiled", golden=dict(f["golden"], inductor=True),
                 env=dict(f["env"], TORCHINDUCTOR_EMULATE_PRECISION_CASTS="1"))
        _, t, _ = self._attn(g, gate="gate", deploy={"o_gate_in_stage": "sigmoid"})
        self.assertEqual((t["deploy"]["inductor_emulate_casts"], t["op_params"]["o_gate_fmt"]), (True, "bf16"))

    def test_a_compiled_golden_with_an_unknown_scope_is_out_of_scope(self):
        f = _synthetic("dense_bf16")
        f = dict(f, model_compile_scope=None, golden=dict(f["golden"], inductor=True))
        _, t, report = self._attn(f, gate="og", deploy={"o_gate_in_stage": "sigmoid"})
        self.assertNotIn("gate_compiled", t["deploy"])
        self.assertFalse(t["resolve_ok"])
        self.assertTrue(report["resolve_notes"][0]["out_of_scope"])

    def test_rms_sigmoid_reads_the_config_eps(self):
        f = dict(_synthetic("dense_bf16"), cfg={"rms_norm_eps": 1e-5})
        _, t, _ = self._attn(f, gate="o_gate", deploy={"o_gate_in_stage": "rms_sigmoid"})
        self.assertTrue(t["resolve_ok"], t)
        self.assertEqual(t["deploy"]["o_norm_eps"], 1e-5)
        self.assertEqual((t["op_params"]["o_gate"], t["op_params"]["o_norm"], t["op_params"]["o_norm_eps"]),
                         ("sigmoid", "rms", 1e-5))
        # no config field: not guessed (the table keeps rms_sigmoid out of scope)
        _, t, report = self._attn(_synthetic("dense_bf16"), gate="o_gate", deploy={"o_gate_in_stage": "rms_sigmoid"})
        self.assertNotIn("o_norm_eps", t["deploy"])
        self.assertFalse(t["resolve_ok"])


class UnchangedLayersTest(unittest.TestCase):
    """Layers without a q / k norm, NoPE or gate (MiMo-like) draft as before."""

    def test_rope_and_attention_requests_are_unchanged(self):
        for kind in ("dense_bf16", "dense_fp8", "moe"):
            with self.subTest(kind=kind):
                stages, _, report = CD.build_stages(_synthetic(kind))
                q, a = _stage(stages, "qk_rope"), _stage(stages, "attn")
                self.assertEqual(q["weights"], ["self_attn.rotary_emb.cos_sin_cache"])
                self.assertEqual([x["name"] for x in q["inputs"]], ["qkv", "positions"])
                self.assertTrue(q["template"]["resolve_ok"])
                self.assertNotIn("qk_norm", q["template"]["deploy"])
                self.assertEqual(q["template"]["op_params"]["pre_norm"], "")
                self.assertEqual(q["template"]["op_params"]["rotary_dim"], 128)
                self.assertTrue(a["template"]["resolve_ok"])
                self.assertEqual(a["template"]["op_params"]["o_gate"], "")
                self.assertEqual([s["id"] for s in stages].count("qk_rope"), 1)
                self.assertTrue(_match(q)["ok"])


class SourceFactsTest(unittest.TestCase):
    """The facts read off a model source (AST) and the Freeze weight index: q / k norm, NoPE, compile scope."""

    SRC = '''
from vllm.model_executor.layers.layernorm import RMSNorm


class ToyAttention(nn.Module):
    def __init__(self, config, rms_norm_eps=1e-6, use_rope=True):
        self.head_dim = config.head_dim
        self.qkv_proj = QKVParallelLinear(config.hidden_size, self.head_dim)
        self.rotary_emb = {rope}
        self.q_norm = {qnorm}
        self.k_norm = {knorm}

    def forward(self, positions, x):
        qkv = self.qkv_proj(x)
        {order}
        return self.attn(q, k, v)


class ToyDecoderLayer(nn.Module):
    def __init__(self, config):
        self.self_attn = ToyAttention(config, rms_norm_eps=config.rms_norm_eps)


{deco}
class ToyModel(nn.Module):
    def __init__(self, config):
        self.layers = [ToyDecoderLayer(config) for _ in range(2)]
'''
    PRE = "q = self.q_norm(q)\n        k = self.k_norm(k)\n        q, k = self.rotary_emb(positions, q, k)"
    POST = "q, k = self.rotary_emb(positions, q, k)\n        q = self.q_norm(q)\n        k = self.k_norm(k)"
    CFG = {"rms_norm_eps": 1e-6, "head_dim": HD}

    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d)
        self.n = 0

    def _facts(self, names, *, rope="get_rope(self.head_dim)", qnorm="RMSNorm(self.head_dim, eps=rms_norm_eps)",
               knorm=None, order=None, deco="@support_torch_compile(dynamic_arg_dims={'x': 0})", dtype="bfloat16",
               shape=(HD,)):
        self.n += 1
        pkg = os.path.join(self.d, "src", f"pkg{self.n}")
        os.makedirs(pkg)
        text = self.SRC.format(rope=rope, qnorm=qnorm, knorm=knorm or qnorm, order=order or self.PRE, deco=deco)
        with open(os.path.join(pkg, "toy.py"), "w") as fh:
            fh.write(text)
        src = MS.read(f"pkg{self.n}.toy:ToyDecoderLayer.forward", os.path.join(self.d, "src"), self.CFG)
        idx = {n: [list(shape) if "norm" in n else [HD], dtype, [1]] for n in names}
        return CD._qk_norm_nope_facts(self.CFG, src, idx, list(idx), idx, HD)

    def test_a_weighted_pre_rope_rmsnorm(self):
        f = self._facts([QN, KN, "self_attn.rotary_emb.cos_sin_cache"])
        self.assertEqual((f["qk_norm_weights"], f["has_qk_norm_weights"], f["qk_norm_weightless"]), ([QN, KN], True, False))
        # eps=rms_norm_eps: the constructor argument the decoder layer passes as config.rms_norm_eps
        self.assertEqual((f["qk_norm_eps"], f["qk_norm_weight_fmt"], f["qk_norm_class"]), (1e-6, "bf16", "RMSNorm"))
        self.assertEqual((f["is_nope"], f["model_compile_scope"]), (False, "compiled"))
        self.assertEqual(self._facts([QN, KN], dtype="float32")["qk_norm_weight_fmt"], "fp32")

    def test_norms_rope_kv_does_not_compute_are_not_recorded(self):
        cases = {"post-rope": dict(order=self.POST),
                 "gain-offset class": dict(qnorm="GemmaRMSNorm(self.head_dim, eps=1e-6)"),
                 "whole-row norm": dict(qnorm="RMSNorm(self.total_num_heads * self.head_dim, eps=1e-6)",
                                        shape=(8 * HD,))}
        for why, kw in cases.items():
            with self.subTest(case=why):
                f = self._facts([QN, KN], **kw)
                self.assertTrue(f["has_qk_norm_weights"])
                self.assertIsNone(f["qk_norm_weight_fmt"])

    def test_a_weightless_norm(self):
        f = self._facts(["self_attn.rotary_emb.cos_sin_cache"],
                        qnorm="RMSNorm(self.head_dim, eps=1e-5, has_weight=False)")
        self.assertEqual((f["has_qk_norm_weights"], f["qk_norm_weightless"], f["qk_norm_weight_fmt"], f["qk_norm_eps"]),
                         (False, True, "", 1e-5))
        # built conditionally: whether this layer has it is decided at run time
        f = self._facts([], qnorm="RMSNorm(self.head_dim, eps=1e-5, has_weight=False) if use_rope else None")
        self.assertIsNone(f["qk_norm_weightless"])
        # a module with weights in its constructor but none in the index: not weightless
        f = self._facts([], qnorm="RMSNorm(self.head_dim, eps=1e-5)")
        self.assertIsNone(f["qk_norm_weightless"])
        # a weightless norm called after the rope is not rope_kv's pre-norm
        f = self._facts([], qnorm="RMSNorm(self.head_dim, eps=1e-5, has_weight=False)", order=self.POST)
        self.assertIsNone(f["qk_norm_weightless"])
        # the attributes assigned something that is not one constructor call: not decided
        f = self._facts([], qnorm="None", order="q, k = self.rotary_emb(positions, q, k)")
        self.assertIsNone(f["qk_norm_weightless"])

    def test_nope(self):
        opt = "get_rope(self.head_dim) if use_rope else None"
        self.assertIs(self._facts([], rope=opt)["is_nope"], True)
        self.assertIs(self._facts(["self_attn.rotary_emb.cos_sin_cache"], rope=opt)["is_nope"], False)
        self.assertIsNone(self._facts([])["is_nope"])         # no buffer, no evidence the module can be absent

    def test_compile_scope(self):
        for deco, want in (("@support_torch_compile", "compiled"), ("@ignore_torch_compile", "ignored"),
                           ("@support_torch_compile(enable_if=lambda c: True)", None), ("", "not_compiled")):
            with self.subTest(deco=deco):
                self.assertEqual(self._facts([QN, KN], deco=deco)["model_compile_scope"], want)

    def test_collect_facts_end_to_end(self):
        os.makedirs(os.path.join(self.d, "src", "pkg"))
        with open(os.path.join(self.d, "src", "pkg", "toy.py"), "w") as fh:
            fh.write(self.SRC.format(rope="get_rope(self.head_dim) if use_rope else None",
                                     qnorm="RMSNorm(self.head_dim, eps=rms_norm_eps)",
                                     knorm="RMSNorm(self.head_dim, eps=rms_norm_eps)", order=self.PRE,
                                     deco="@support_torch_compile"))
        os.makedirs(os.path.join(self.d, "model"))
        cfg = {"hidden_size": 1024, "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": HD,
               "rms_norm_eps": 1e-6, "torch_dtype": "bfloat16"}
        with open(os.path.join(self.d, "model", "config.json"), "w") as fh:
            json.dump(cfg, fh)
        t = os.path.join(self.d, "task")
        os.makedirs(os.path.join(t, "layer_weights"))
        params = {"input_layernorm.weight": [[1024], "bfloat16"],
                  "self_attn.qkv_proj.weight": [[(8 + 4) * HD, 1024], "bfloat16"],
                  "self_attn.o_proj.weight": [[1024, 8 * HD], "bfloat16"],
                  QN: [[HD], "bfloat16"], KN: [[HD], "bfloat16"]}
        with open(os.path.join(t, "layer_weights", "rank0.json"), "w") as fh:
            json.dump({"params": {n: e + [_rowmajor(e[0])] for n, e in params.items()}}, fh)
        log = ("compilation_config={'mode': <CompilationMode.NONE: 0>, 'backend': 'inductor', 'pass_config': "
               "{'fuse_norm_quant': False, 'enable_qk_norm_rope_fusion': False, 'fuse_rope_kvcache': False, "
               "'fuse_qk_norm_rope_kvcache': False}, 'cudagraph_mode': <CUDAGraphMode.NONE: 0>}")
        with open(os.path.join(t, "server.log"), "w") as fh:
            fh.write(log + "\n")
        with open(os.path.join(t, "meta.json"), "w") as fh:
            json.dump({"tp": 1, "gfx": "gfx942", "model_path": os.path.join(self.d, "model"), "widths": [1],
                       "target_callable": "pkg.toy:ToyDecoderLayer.forward", "regime": {"env": {}}}, fh)
        with mock.patch.dict(os.environ, {"MK_VLLM_SRC": os.path.join(self.d, "src")}):
            f = CD.collect_facts(t)
        self.assertEqual((f["is_nope"], f["rotary_dim_or_none"]), (True, 0))
        self.assertEqual((f["has_qk_norm_weights"], f["qk_norm_eps"], f["qk_norm_weight_fmt"]), (True, 1e-6, "bf16"))
        self.assertEqual(f["model_compile_scope"], "compiled")
        self.assertEqual({k: f["golden"][k] for k in ("qk_norm_rope_fusion", "fuse_qk_norm_rope_kvcache",
                                                      "fuse_rope_kvcache")},
                         {"qk_norm_rope_fusion": False, "fuse_qk_norm_rope_kvcache": False, "fuse_rope_kvcache": False})


class GoldenAndLintTest(unittest.TestCase):
    def test_golden_reads_the_rope_passes(self):
        ln = ("compilation_config={'mode': <CompilationMode.VLLM_COMPILE: 3>, 'backend': 'inductor', 'pass_config': "
              "{'enable_qk_norm_rope_fusion': True, 'fuse_rope_kvcache': False, 'fuse_qk_norm_rope_kvcache': True}}")
        g = CD._golden({}, ln)
        self.assertEqual((g["qk_norm_rope_fusion"], g["fuse_rope_kvcache"], g["fuse_qk_norm_rope_kvcache"]),
                         (True, False, True))
        # not logged under a compiled golden: not recorded; an eager engine runs no pass
        g = CD._golden({}, "compilation_config={'mode': <CompilationMode.VLLM_COMPILE: 3>, 'backend': 'inductor'}")
        self.assertIsNone(g["qk_norm_rope_fusion"])
        g = CD._golden({"engine": {"enforce_eager": True}}, "")
        self.assertEqual((g["qk_norm_rope_fusion"], g["fuse_rope_kvcache"]), (False, False))

    def test_roles_and_lint(self):
        names = ["self_attn.q_norm.weight", "self_attn.k_norm.weight", "attn.query_norm.weight"]
        self.assertEqual(CA.resolve_weight("self_attn.q_norm", names), "self_attn.q_norm.weight")
        self.assertEqual(CA.resolve_weight("self_attn.q_norm", ["attn.query_norm.weight"]), "attn.query_norm.weight")
        self.assertEqual(CA.resolve_weight("self_attn.k_norm", ["self_attention.k_layernorm.weight"]),
                         "self_attention.k_layernorm.weight")
        self.assertEqual(CA.role_of("self_attn.q_norm.weight"), "self_attn.q_norm")
        self.assertEqual(CA.role_of("self_attn.qkv_proj.weight"), "self_attn.qkv_proj")
        self.assertIsNone(CA.role_of("self_attn.rotary_emb.cos_sin_cache"))
        self.assertEqual(CD.lint_recipes([r for r in CD.list_recipes() if r["id"] == "attn_qkv_paged"]), [])
        dmap = CD.load_deploy_map()["tables"]
        for table in ATTN_TABLES:
            for op in ("rope_kv", "decode_attention"):
                inputs = BT.load(table)["ops"][op]["inputs"]
                self.assertLessEqual(set(k for k in dmap[table][op] if not k.startswith("_")), set(inputs))

    def test_no_model_names_in_the_new_code_paths(self):
        import ast
        for mod, fns in (("contract_draft.py", ("_qk_norm_nope_facts", "_module_calls", "_kw_value")),
                         ("contract_aliases.py", ("role_of",)),
                         ("model_source.py", ("compile_scope", "_chain_scope", "_decorator_scope", "self_call_lines"))):
            tree = ast.parse(open(os.path.join(os.path.join(os.path.dirname(_HERE), "scripts"), mod)).read())
            found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in fns]
            self.assertEqual(len(found), len(fns), mod)
            for fn in found:
                consts = " ".join(n.value.lower() for n in ast.walk(fn) if isinstance(n, ast.Constant)
                                  and isinstance(n.value, str))
                for name in ("deepseek", "qwen", "kimi", "mimo", "muse", "spark", "llama", "gemma"):
                    self.assertNotIn(name, consts, (mod, fn.name))


if __name__ == "__main__":
    unittest.main()
