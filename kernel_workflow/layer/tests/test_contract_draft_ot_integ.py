"""CPU tests of the OT A1-A4 integration in contract_draft / model_source / the recipes (no model name in the code
under test):

* deploy_map sources: ``name_fact`` / ``tensor_leaf`` (a tensor a fact names), ``weight_attr`` (a tensor attribute
  Freeze recorded), ``capture_arg`` (an argument of the captured boundary calls, named by a table's ref
  call_args), ``image_probe`` (only on the Freeze image), ``model_sub_attr_class`` with ``all``, the empty
  tensor suffix (a role naming a bare parameter);
* ``_absent_weight_tensors`` skips name_fact rules (and still drops a request whose role tensors are absent);
* ``native_specs``: the knowledge op (``native_fallback``) stays the native when the backend also resolves;
* model_source records ``SiluAndMulWithClamp(...)`` calls and every class an attribute is assigned;
* the recipes request the A1-A4 templates, and lint-recipes is clean;
* the real DeepSeek-V4 gold tasks (read-only, skipped when absent) draft the expected template requests.

Fix round (review F1-F5): image probes need the Freeze image digest too; aiter_mhc_fused includes the folded-norm
half of vLLM's dispatch; ``model_sub_ctor_kw`` (the shared expert's constructor keyword) for act_limit /
epilogue_act; the fused-shared / router-weight-on-input inputs have rules; the name_fact-skip test uses a
name_fact rule that also carries a role whose suffix is absent (it fails without the skip).
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import backend_table as BT  # noqa: E402
import contract_draft as CD  # noqa: E402
import model_source as MS  # noqa: E402

_DEV = os.environ.get("MK_DEV_DATA", "")   # dev-only data root (replaces <dev>); tests needing it skip when unset
GOLD = os.path.join(_DEV, "fc_test_v3/T5b/run/mono_DeepSeek-V4-Flash_20261117_163650/layers")
T5B_CSA_MOE = os.path.join(GOLD, "DeepSeek-V4-Flash_csa_moe_tp4_task")
T5B_SWA_HASH = os.path.join(GOLD, "DeepSeek-V4-Flash_swa_hashmoe_tp4_task")


def _facts(**kw):
    f = {"weight_index": {}, "all_names": [], "stride_source": {}, "weight_strides": {}}
    f.update(kw)
    # strides as collect_facts reads them (contract_draft.weight_strides over the index)
    st, src = CD.weight_strides({"params": f["weight_index"]}, "/nonexistent/rank0.pt")
    f["weight_strides"], f["stride_source"] = {**st, **f["weight_strides"]}, {**src, **f["stride_source"]}
    return f


class NameFactTest(unittest.TestCase):
    """OT-A1 R3: a tensor named by a collect_facts key (a block scale a repack moved onto the module)."""

    F = _facts(shared_gate_up_scale="m._s", weight_index={"m._s": [[8, 32], "float32", [32, 1]]},
               all_names=["m._s"])

    def v(self, spec, facts=None):
        return CD.deploy_value(spec, facts or self.F, {}, {})

    def test_shape_stride_dtype_and_leaf(self):
        self.assertEqual(self.v({"from": "weight_shape", "name_fact": "shared_gate_up_scale"}), ([8, 32], None))
        self.assertEqual(self.v({"from": "weight_stride", "name_fact": "shared_gate_up_scale"}), ([32, 1], None))
        self.assertEqual(self.v({"from": "weight_dtype", "name_fact": "shared_gate_up_scale"}), ("fp32", None))
        self.assertEqual(self.v({"from": "tensor_leaf", "name_fact": "shared_gate_up_scale"}), ("_s", None))

    def test_missing_fact_or_entry_is_reported(self):
        v, why = self.v({"from": "weight_shape", "name_fact": "no_such_fact"})
        self.assertIsNone(v)
        self.assertIn("names no tensor", why)
        v, why = self.v({"from": "weight_shape", "name_fact": "x"}, _facts(x="not.indexed"))
        self.assertIsNone(v)
        self.assertIn("not in the Freeze weight index", why)
        self.assertIsNone(self.v({"from": "tensor_leaf"})[0])          # tensor_leaf needs name_fact

    def test_absent_tensor_check_skips_name_fact_rules(self):
        f = _facts(all_names=["m.proj.weight"], weight_index={"m.proj.weight": [[4, 4], "float8_e4m3fnuz", [4, 1]]})
        # fix round (review F5): the name_fact rule also carries the template's weight role and a role suffix the
        # loaded layer does not hold -- the fact names the tensor, so the role suffix must not drop the request
        rules = {"scale_stride": {"from": "weight_stride", "name_fact": "shared_gate_up_scale", "role": "$weight",
                                  "tensor": ["weight_scale_inv"]},
                 "weight_stride": {"from": "weight_stride", "role": "$weight", "tensor": ["weight"]}}
        with mock.patch.dict(CD.CA.WEIGHT_ALIASES, {"toy.proj": ("m.proj",)}):
            self.assertEqual(CD._absent_weight_tensors(rules, f, {"weight": "toy.proj"}), [])
            # c1.8 kept: a role-suffix rule whose tensor the loaded layer does not hold drops the request
            rules["scale"] = {"from": "weight_stride", "role": "$weight", "tensor": ["weight_scale_inv"]}
            self.assertEqual(CD._absent_weight_tensors(rules, f, {"weight": "toy.proj"}),
                             ["toy.proj:weight_scale_inv"])


class WeightAttrTest(unittest.TestCase):
    """OT-A1 R4: a tensor attribute Freeze recorded (weight index tensor_attrs)."""

    BASE = dict(all_names=["m.proj.weight"], weight_index={"m.proj.weight": [[4, 4], "float8_e4m3fnuz", [4, 1]]})
    SPEC = {"from": "weight_attr", "role": "$weight", "tensor": ["weight"], "attr": "is_shuffled"}
    RULE = {"from": "expr", "expr": "flag if flag is not None else moved",
            "bind": {"flag": dict(SPEC, null_ok=True), "moved": {"from": "fact", "key": "repacked", "null_ok": True}}}

    def v(self, spec, **kw):
        with mock.patch.dict(CD.CA.WEIGHT_ALIASES, {"toy.proj": ("m.proj",)}):
            return CD.deploy_value(spec, _facts(**self.BASE, **kw), {"weight": "toy.proj"}, {})

    def test_recorded_flag_wins_over_the_fallback(self):
        self.assertEqual(self.v(self.SPEC, tensor_attrs={"is_shuffled": {"m.proj.weight": True}}), (True, None))
        # the attribute recorded (some tensor carries it), this one not listed: it does not carry it
        other = {"is_shuffled": {"m.other.weight": True}}
        self.assertEqual(self.v(self.SPEC, tensor_attrs=other), (False, None))
        self.assertEqual(self.v(self.RULE, tensor_attrs=other, repacked=True), (False, None))
        self.assertEqual(self.v(self.RULE, tensor_attrs={"is_shuffled": {"m.proj.weight": True}}, repacked=False),
                         (True, None))

    def test_old_index_falls_back_or_reports(self):
        v, why = self.v(self.SPEC, tensor_attrs=None)
        self.assertIsNone(v)
        self.assertIn("tensor_attrs", why)
        self.assertEqual(self.v(self.RULE, tensor_attrs=None, repacked=True), (True, None))
        self.assertEqual(self.v(self.RULE, tensor_attrs=None)[0], None)                # neither: not recorded


class CaptureArgTest(unittest.TestCase):
    """OT-A4: an argument of the captured fused stream call, named by aiter_mhc:hc_post_pre's ref call_args."""

    CALL = {"args": [{"shape": [1, 4096], "dtype": "bfloat16"}] * 7 + [1e-6, 1e-6, 1e-6, 2.0, 20],
            "kwargs": {"norm_weight": {"shape": [4096], "dtype": "bfloat16"}, "norm_eps": 1e-6}}

    def f(self, calls):
        return _facts(meta={"stage_boundaries_captured": ["mhc_fused_post_pre"]}, boundary_calls={},
                      capture_args={"mhc_fused_post_pre": calls})

    def v(self, calls, **spec):
        s = dict({"from": "capture_arg", "boundary": "hc_post_pre", "names": "aiter_mhc:hc_post_pre"}, **spec)
        return CD.deploy_value(s, self.f(calls), {}, {})

    def test_positional_by_table_name_and_tensor_kwarg(self):
        self.assertEqual(self.v([self.CALL, self.CALL], arg="post_mult"), (2.0, None))
        self.assertEqual(self.v([self.CALL], arg="iters"), (20, None))
        self.assertEqual(self.v([self.CALL], kwarg="norm_weight", test="is_tensor"), (True, None))
        unfolded = dict(self.CALL, kwargs={})
        self.assertEqual(self.v([unfolded], kwarg="norm_weight", test="is_tensor"), (False, None))

    def test_disagreeing_calls_or_no_capture_are_not_read(self):
        other = dict(self.CALL, args=self.CALL["args"][:10] + [1.0, 20])
        v, why = self.v([self.CALL, other], arg="post_mult")
        self.assertIsNone(v)
        self.assertIn("disagree", why)
        self.assertEqual(self.v([self.CALL, other], arg="post_mult", call=1), (1.0, None))
        self.assertIsNone(self.v([], arg="post_mult")[0])
        self.assertIsNone(self.v([self.CALL], arg="no_such_arg")[0])
        self.assertIsNone(self.v([self.CALL], arg="x")[0])          # a tensor is not a scalar value


class ImageProbeTest(unittest.TestCase):
    """OT-A3 R3 / A4: serving-image facts only on the Freeze image."""

    def test_other_image_is_not_read(self):
        f = _facts(meta={"framework": {"name": "vllm", "version": "0.0.0+not.this.image"}})
        with mock.patch.object(CD, "_installed_version", return_value="9.9.9"):
            v, why = CD.image_probe("triton_kernels_version", f)
        self.assertIsNone(v)
        self.assertIn("is not the Freeze image", why)
        v, why = CD.image_probe("triton_kernels_version", _facts(meta={}))
        self.assertIsNone(v)
        self.assertIsNone(CD.image_probe("no_such_probe", f)[0])

    def test_same_vllm_other_image_digest_is_not_read(self):
        # fix round (review F2): the probed packages (aiter, triton_kernels) are versioned apart from vllm and
        # Freeze records no version of them: the image digest must match too, else the input is missing
        f = _facts(meta={"framework": {"name": "vllm", "version": "1.2.3", "image_digest": "sha256:aaa"}})
        no_digest = _facts(meta={"framework": {"name": "vllm", "version": "1.2.3"}})
        with mock.patch.object(CD, "_installed_version", return_value="1.2.3"), \
                mock.patch.dict(CD._IMAGE_PROBE_CACHE, clear=True), \
                mock.patch("subprocess.run") as run:
            for env, facts in (({CD.IMAGE_DIGEST_ENV: "sha256:bbb"}, f), ({}, f),
                               ({CD.IMAGE_DIGEST_ENV: "sha256:aaa"}, no_digest)):
                with mock.patch.dict(os.environ, env, clear=False):
                    if not env:
                        os.environ.pop(CD.IMAGE_DIGEST_ENV, None)
                    for key in ("triton_kernels_version", "aiter_mhc_fused_post_pre", "aiter_mhc_fused_post_pre_norm"):
                        v, why = CD.image_probe(key, facts)
                        self.assertIsNone(v, (key, env))
                        self.assertIn("digest", why)
                        self.assertIn(CD.IMAGE_PROBE_PACKAGES[key][0], why)
            self.assertEqual(run.call_count, 0)

    def test_same_image_runs_the_probe_once(self):
        f = _facts(meta={"framework": {"name": "vllm", "version": "1.2.3", "image_digest": "sha256:aaa"}})
        done = mock.Mock(returncode=0, stdout="noise\nIMAGE_PROBE=\"3.8\"\n", stderr="")
        with mock.patch.object(CD, "_installed_version", return_value="1.2.3"), \
                mock.patch.dict(os.environ, {CD.IMAGE_DIGEST_ENV: "sha256:aaa"}), \
                mock.patch.dict(CD._IMAGE_PROBE_CACHE, clear=True), \
                mock.patch("subprocess.run", return_value=done) as run:
            self.assertEqual(CD.image_probe("triton_kernels_version", f), ("3.8", None))
            self.assertEqual(CD.deploy_value({"from": "image_probe", "key": "triton_kernels_version"}, f, {}, {}),
                             ("3.8", None))
            self.assertEqual(run.call_count, 1)
            env = run.call_args.kwargs["env"]
            self.assertEqual((env["HIP_VISIBLE_DEVICES"], env["CUDA_VISIBLE_DEVICES"]), ("", ""))


class RoleTensorTest(unittest.TestCase):
    def test_empty_suffix_is_the_role_itself(self):
        f = _facts(all_names=["hc_attn_fn"], weight_index={"hc_attn_fn": [[24, 16384], "float32", [16384, 1]]})
        self.assertEqual(CD.role_tensor(f, "hc.attn_fn", [""]), "hc_attn_fn")
        self.assertIsNone(CD.role_tensor(f, "hc.ffn_fn", [""]))
        self.assertEqual(CD.deploy_value({"from": "weight_stride", "role": "$weight", "tensor": [""]}, f,
                                         {"weight": "hc.attn_fn"}, {}), ([16384, 1], None))
        self.assertEqual(CD.deploy_value({"from": "weight_dtype", "role": "$weight", "tensor": [""], "optional": False},
                                         f, {"weight": "hc.attn_fn"}, {}), ("fp32", None))


class NativeSpecsTest(unittest.TestCase):
    STAGE = {"native": {"backend": "$moe_backend", "op": "router_topk"},
             "native_fallback": {"backend": "$moe_knowledge_backend", "op": "router"}}

    def test_knowledge_op_stays_native_when_both_resolve(self):
        both = {"moe_backend": "tbl", "moe_knowledge_backend": "tbl"}
        self.assertEqual(CD.native_specs(self.STAGE, both), [("native", "tbl", "router")])
        self.assertEqual(CD.native_specs(self.STAGE, {"moe_backend": "tbl", "moe_knowledge_backend": ""}),
                         [("native", "tbl", "router_topk")])
        self.assertEqual(CD.native_specs(self.STAGE, {"moe_backend": "", "moe_knowledge_backend": "kt"}),
                         [("native", "kt", "router")])
        self.assertEqual(CD.native_specs(self.STAGE, {}), [])


class ModelSourceTest(unittest.TestCase):
    SRC = '''
class SiluAndMul:
    pass
class SiluAndMulWithClamp:
    def __init__(self, limit, alpha=1.0, beta=0.0): pass
class Mlp:
    def __init__(self, config, swiglu_limit=None):
        if swiglu_limit is not None:
            self.act_fn = SiluAndMulWithClamp(swiglu_limit)
        else:
            self.act_fn = SiluAndMul()
class Layer:
    def __init__(self, config):
        self.mlp = Mlp(config, swiglu_limit=config.swiglu_limit)
'''

    def test_clamp_call_and_every_assigned_class(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        os.makedirs(os.path.join(d, "pkg"))
        open(os.path.join(d, "pkg", "toy.py"), "w").write(self.SRC)
        s = MS.read("pkg.toy:Layer.forward", d, {"swiglu_limit": 10.0})
        self.assertIn("SiluAndMulWithClamp", s["calls"])
        self.assertEqual(MS.kw(s, ["SiluAndMulWithClamp"], "alpha", absent=1.0), 1.0)
        self.assertEqual(MS.kw(s, ["SiluAndMulWithClamp"], "_args"), ["swiglu_limit"])
        self.assertEqual(sorted(MS.attr_classes(s, "Mlp.act_fn")), ["SiluAndMul", "SiluAndMulWithClamp"])
        self.assertEqual(MS.attr_classes(s, "Mlp.no_such"), [])
        f = _facts(model_src=s, all_names=["mlp.down.weight"], weight_index={"mlp.down.weight": [[2, 2], "bf16"]})
        spec = {"from": "model_sub_attr_class", "module": "$act", "attr": "act_fn", "all": True}
        v, _ = CD.deploy_value(spec, f, {"act": "mlp"}, {})
        self.assertEqual(sorted(v), ["SiluAndMul", "SiluAndMulWithClamp"])


class RecipeRequestTest(unittest.TestCase):
    def _stage(self, rid, sid, when=None):
        r = next(r for r in CD.list_recipes() if r["id"] == rid)
        return [s for s in r["stages"] if s["id"] == sid and (when is None or when in str(s.get("when")))]

    def test_requests_and_lint(self):
        self.assertEqual(CD.lint_recipes(), [])
        rep = self._stage("moe_routed", "shared_gate_up")
        rep = [s for s in rep if "shared_gate_up_repacked" in s["when"] and "!shared_gate_up_repacked" not in s["when"]]
        self.assertEqual(rep[0]["template"]["backend"], "vllm/fp8_bpreshuffle_linear")
        hashed = [s for s in self._stage("moe_routed", "router") if s.get("when") == "has_hash_router"]
        self.assertEqual(hashed[0]["template"], {"op": "router_topk", "backend": "$moe_backend_path", "weight": "mlp.router"})
        for rid, sid, w, n in (("hc_stream_attn", "hc_attn", "hc.attn_fn", "input_layernorm"),
                               ("hc_stream_ffn", "hc_ffn", "hc.ffn_fn", "post_attention_layernorm")):
            t = self._stage(rid, sid)[0]["template"]
            self.assertEqual(t, {"op": "hc_stream", "backend": "vllm/aiter_mhc", "weight": w, "norm": n})
        tables = CD.load_deploy_map()["tables"]
        for be, op in (("fp8_bpreshuffle_linear", "linear"), ("triton_unfused_mxfp4_moe", "router_topk"),
                       ("triton_unfused_mxfp4_moe", "moe_experts"), ("aiter_mhc", "hc_stream")):
            inputs = BT.load(be)["ops"][op]["inputs"]
            self.assertEqual([k for k, s in inputs.items() if "default" not in s and k not in tables[be][op]], [],
                             (be, op))


def _rule(table, op, name):
    return CD.load_deploy_map()["tables"][table][op][name]


class AiterMhcFusedNormTest(unittest.TestCase):
    """Fix round (review F1): aiter_mhc_fused is vLLM's own forward_hip decision -- a folded norm also needs
    HAS_AITER_MHC_FUSED_NORM (the fused op takes norm_weight / norm_eps)."""

    CALL = CaptureArgTest.CALL

    def v(self, imp, norm_ok, folded, gfx="gfx942"):
        call = self.CALL if folded else dict(self.CALL, kwargs={})
        f = _facts(meta={"stage_boundaries_captured": ["mhc_fused_post_pre"]}, boundary_calls={},
                   capture_args={"mhc_fused_post_pre": [call]}, gfx=gfx)
        probes = {"aiter_mhc_fused_post_pre": (imp, None), "aiter_mhc_fused_post_pre_norm": (norm_ok, None)}
        with mock.patch.object(CD, "image_probe", side_effect=lambda k, _f: probes[k]):
            return CD.deploy_value(_rule("aiter_mhc", "hc_stream", "aiter_mhc_fused"), f, {}, {})

    def test_folded_norm_needs_the_norm_taking_op(self):
        self.assertEqual(self.v(True, False, True), (False, None))     # vLLM runs the torch native path
        self.assertEqual(self.v(True, True, True), (True, None))
        self.assertEqual(self.v(True, False, False), (True, None))     # no folded norm: the norm half is moot
        self.assertEqual(self.v(False, True, True), (False, None))
        self.assertEqual(self.v(True, True, True, gfx="gfx90a"), (False, None))

    def test_unreadable_norm_probe_is_not_a_guess(self):
        f = _facts(meta={"stage_boundaries_captured": ["mhc_fused_post_pre"]}, boundary_calls={},
                   capture_args={"mhc_fused_post_pre": [self.CALL]}, gfx="gfx942")
        probes = {"aiter_mhc_fused_post_pre": (True, None), "aiter_mhc_fused_post_pre_norm": (None, "other image")}
        with mock.patch.object(CD, "image_probe", side_effect=lambda k, _f: probes[k]):
            v, why = CD.deploy_value(_rule("aiter_mhc", "hc_stream", "aiter_mhc_fused"), f, {}, {})
        self.assertIsNone(v)
        self.assertIn("other image", why)


class SharedCtorKwTest(unittest.TestCase):
    """Fix round (review F3): fp8_bpreshuffle_linear act_limit / epilogue_act read the swiglu_limit the shared
    expert's constructor call receives, not config.swiglu_limit by name."""

    def facts(self, kw, args=(), cfg_limit=10.0):
        src = {"layer_class": "Layer", "attrs": {"ffn": "Moe", "Moe.shared_experts": "Mlp"},
               "attrs_all": {"Mlp.act_fn": ["SiluAndMulWithClamp", "SiluAndMul"]},
               "self_exprs": {"Layer": {"ffn": ["Moe(config)"]}, "Moe": {"lim": ["config.swiglu_limit"],
                                                                         "two": ["1.0", "2.0"]}},
               "attr_calls": {"Moe.shared_experts": [{"call": "Mlp", "kwargs": kw, "args": list(args)}]}}
        names = ["ffn.shared_experts.gate_up_proj.weight"]
        return _facts(all_names=names, weight_index={names[0]: [[8, 4], "float8_e4m3fnuz", [4, 1]]},
                      model_src=src, cfg={"swiglu_limit": cfg_limit})

    def v(self, name, facts):
        with mock.patch.dict(CD.CA.WEIGHT_ALIASES, {"toy.shared": ("ffn.shared_experts",)}):
            return CD.deploy_value(_rule("fp8_bpreshuffle_linear", "linear", name), facts, {"act": "toy.shared"}, {})

    def test_the_keyword_the_call_receives(self):
        self.assertEqual(self.v("act_limit", self.facts({"swiglu_limit": {"unresolved": "self.lim"}})), (10.0, None))
        self.assertEqual(self.v("act_limit", self.facts({"swiglu_limit": {"unresolved": "config.swiglu_limit"}},
                                                        cfg_limit=7.0)), (7.0, None))
        # the call passes None (or another literal) although the config has the field: the call's value
        self.assertEqual(self.v("act_limit", self.facts({"swiglu_limit": None})), (None, None))
        self.assertEqual(self.v("act_limit", self.facts({"swiglu_limit": 3.0})), (3.0, None))
        self.assertEqual(self.v("epilogue_act", self.facts({"swiglu_limit": None})), ("silu", None))

    def test_unreadable_keyword_is_not_the_config_field(self):
        for kw, args in (({}, ("h", "i", "silu", "lim")), ({}, ()), ({"swiglu_limit": {"unresolved": "self.two"}}, ()),
                         ({"swiglu_limit": {"unresolved": "limit * 2"}}, ())):
            v, why = self.v("act_limit", self.facts(kw, args))
            self.assertIsNone(v, kw)
            self.assertTrue(why, kw)
        self.assertEqual(_rule("fp8_bpreshuffle_linear", "linear", "act_limit")["from"], "model_sub_ctor_kw")


class FusedSharedRuleTest(unittest.TestCase):
    """Fix round (review F4): the fused-shared-expert and router-weight-on-input inputs are bound to recorded
    state (meta.regime.env, the config, the MoE constructor call), so their out_of_scope guards can fire."""

    def v(self, op, name, **kw):
        return CD.deploy_value(_rule("triton_unfused_mxfp4_moe", op, name), _facts(**kw), {}, {})

    def test_env_and_shared_expert_decide_the_fusion(self):
        on = {"VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS": "1"}
        for op, name in (("router_topk", "fused_shared_experts"), ("moe_experts", "fuse_shared_into_routed")):
            with self.subTest(name=name):
                self.assertEqual(self.v(op, name, env=on, cfg={"n_shared_experts": 1}), (True, None))
                self.assertEqual(self.v(op, name, env=on, cfg={"n_shared_experts": 0}), (False, None))
                self.assertEqual(self.v(op, name, env=on, cfg={}), (False, None))
                self.assertEqual(self.v(op, name, env={"VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS": "0"},
                                        cfg={"n_shared_experts": 1}), (False, None))
                # env not set: vLLM's default (False), left to the table default False
                self.assertIs(self.v(op, name, env={}, cfg={"n_shared_experts": 1})[0], CD._OMIT)

    def test_apply_router_weight_on_input_from_the_moe_call(self):
        src = lambda kw: {"calls": {"FusedMoEFactory": [dict(kw, _class="Moe")]}}  # noqa: E731
        self.assertEqual(self.v("moe_experts", "apply_router_weight_on_input",
                                model_src=src({"apply_router_weight_on_input": True})), (True, None))
        self.assertEqual(self.v("moe_experts", "apply_router_weight_on_input", model_src=src({})), (False, None))

    def test_the_guards_now_fire(self):
        t = BT.load("triton_unfused_mxfp4_moe")
        for op, name in (("router_topk", "fused_shared_experts"), ("moe_experts", "fuse_shared_into_routed"),
                         ("moe_experts", "apply_router_weight_on_input")):
            self.assertIn(name, t["ops"][op]["inputs"])
            self.assertTrue(any(name in o["when"] for o in t["ops"][op].get("out_of_scope") or []), name)
            self.assertIn(name, CD.load_deploy_map()["tables"]["triton_unfused_mxfp4_moe"][op], name)


def _on_freeze_image(task):
    try:
        fw = json.load(open(os.path.join(task, "meta.json"))).get("framework") or {}
    except (OSError, ValueError):
        return False
    try:
        from importlib import metadata
        have = metadata.version(fw.get("name") or "vllm")
    except Exception:
        return False
    return have == fw.get("version") and os.environ.get("IMAGE_DIGEST") == fw.get("image_digest")


@unittest.skipUnless(bool(_DEV) and os.path.isfile(os.path.join(T5B_CSA_MOE, "meta.json")),
                     "needs the DSv4 gold tasks (MK_DEV_DATA)")
@unittest.skipUnless(_on_freeze_image(T5B_CSA_MOE), "the image probes read only on the Freeze image (vllm + digest)")
class RealDsv4DraftTest(unittest.TestCase):
    """The real frozen tasks (read-only): build_stages requests and resolves the A1-A4 templates."""

    def stages(self, task):
        f = CD.collect_facts(task)
        stages, _, report = CD.build_stages(f)
        return f, {s["id"]: s for s in stages}, report

    def test_score_routed_layer(self):
        f, by, report = self.stages(T5B_CSA_MOE)
        self.assertEqual(report["backends"]["unresolved"], [])
        self.assertEqual(report["backends"]["moe_table"], "triton_unfused_mxfp4_moe")
        want = {"hc_attn": ("hc_stream", "vllm/aiter_mhc"), "hc_ffn": ("hc_stream", "vllm/aiter_mhc"),
                "router": ("router_topk", "vllm/triton_unfused_mxfp4_moe"),
                "shared_gate_up": ("linear", "vllm/fp8_bpreshuffle_linear"),
                "shared_down": ("linear", "vllm/fp8_block_linear"),
                "experts_ar": ("moe_experts", "vllm/triton_unfused_mxfp4_moe")}
        for sid, (op, be) in want.items():
            t = by[sid]["template"]
            self.assertEqual((t["op"], t["backend"], t["resolve_ok"]), (op, be, True), sid)
        self.assertIsNone(by["attn"]["template"])
        for n in report["resolve_notes"]:
            if n["stage"] in want:
                self.assertEqual((n.get("missing"), n.get("out_of_scope")), ([], []), n)
        self.assertEqual(by["shared_gate_up"]["template"]["op_params"]["epilogue"], "silu_mul_clamp")
        self.assertEqual(by["hc_attn"]["template"]["deploy"]["post_mult"], 2.0)
        # fix round: vLLM's own aiter decision (folded norm + norm-taking op), the shared expert's ctor keyword,
        # the fusion / router-weight inputs read from recorded state (env unset -> the table default False)
        for sid in ("hc_attn", "hc_ffn"):
            d = by[sid]["template"]
            self.assertEqual((d["deploy"]["aiter_mhc_fused"], d["deploy"]["norm_folded"]), (True, True), sid)
        g = by["shared_gate_up"]["template"]
        self.assertEqual((g["deploy"]["act_limit"], g["deploy_sources"]["act_limit"]), (10.0, "model_sub_ctor_kw"))
        e = by["experts_ar"]["template"]
        self.assertEqual((e["deploy"]["apply_router_weight_on_input"], e["deploy_sources"]["apply_router_weight_on_input"]),
                         (False, "model_kw"))
        self.assertNotIn("fuse_shared_into_routed", e["deploy"])
        self.assertNotIn("fused_shared_experts", by["router"]["template"]["deploy"])
        self.assertEqual(by["experts_ar"]["template"]["deploy"]["prepare_finalize"],
                         "MoEPrepareAndFinalizeNoDPEPModular")

    def test_hash_routed_layer(self):
        _, by, _ = self.stages(T5B_SWA_HASH)
        t = by["router"]["template"]
        self.assertEqual((t["op"], t["resolve_ok"], t["op_params"]["selection"]), ("router_topk", True, "table"))


if __name__ == "__main__":
    unittest.main()
