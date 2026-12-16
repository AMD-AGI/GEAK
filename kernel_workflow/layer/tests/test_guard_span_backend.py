"""mk_runtime.guard + fuse_gate.guard_doc: (1) a state page larger than the kernel's span (vLLM's hybrid allocator pads
the KDA / Mamba state page up to the attention page) is admitted when the framework's per-state views have the
contracted in-page layout, refused when they do not; an mk_guard.json written before ``span`` keeps its behaviour;
(2) ``backends``: the native sub-modules' backend (fp8 MoE oracle backend, aiter's in-place shuffle) is compared at
admit time, a mismatch refuses with category ``backend``; (3) a kernel checked on sorted MoE top-k
(``MK_SORTED_MOE_TOPK=1``) runs only when the live router sorts or the adapter declares order independence;
(4) guard_retrofit keeps a handback's support.json in step and builds D2 variants with their own spans. GLM-5.3-Flash kda_moe numbers (TP4): conv bf16 [3, 6144] + recurrent fp32 [16, 128, 128]."""
import enum
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_mk_guard import FG, G, VLLM_FW, FakeT, GuardBase, _w  # noqa: E402

import guard_retrofit as GR  # noqa: E402

CONV, REC = 3 * 6144 * 2, 16 * 128 * 128 * 4       # 36864 + 1048576 = 1085440 (the harness's unpadded page)
SPAN = CONV + REC
PADDED = 13415424                                 # the server's page (block size 1152 with the MLA / indexer page)
BASE = 0x7f0000000000
LAYOUT = [{"dtype": "torch.bfloat16", "shape": [3, 6144], "offset": 0, "bytes": CONV},
          {"dtype": "torch.float32", "shape": [16, 128, 128], "offset": CONV, "bytes": REC}]
STATE = {"key": "language_model.model.layers.4.self_attn", "path": "self_attn", "legacy": True,
         "registered_by_prefix": True, "block_size": 139264, "tokens_per_entry": 1, "entries_per_block": 139264,
         "page_shape": [1, 1, SPAN], "page_dtype": "int8", "kv_cache_dtype": "torch.int8", "value_format": "bytes:int8"}
W13 = "mlp.experts.routed_experts.w13_weight"
WEIGHTS = {"params": {W13: [[288, 1024, 4096], "float8_e4m3fnuz", [4194304, 4096, 1]],
                      "mlp.gate.weight": [[288, 4096], "bfloat16", [4096, 1]]}}


def states(pages=7, page=SPAN, conv_shape=(3, 6144), rec_off=CONV, rec_dtype="torch.float32"):
    conv = FakeT("torch.bfloat16", (pages,) + tuple(conv_shape), (page // 2, conv_shape[1], 1), 2, BASE)
    rec = FakeT(rec_dtype, (pages, 16, 128, 128), (page // 4, 128 * 128, 128, 1), 4, BASE + rec_off)
    return (conv, rec)


def raw(pages=7, page=SPAN, last=None):
    """The adapter's int8 page view: [pages, 1, 1, last] with the framework's page stride."""
    last = page if last is None else last
    return FakeT("torch.int8", (pages, 1, 1, last), (page, last, last, 1), 1, BASE)


class NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def modules(self):
        return [m for _, m in self.named_modules()]

    def named_modules(self):
        out = [("", self)]
        for k, v in vars(self).items():
            if isinstance(v, NS):
                out += [(f"{k}.{n}" if n else k, m) for n, m in v.named_modules()]
        return out


class Backend(enum.Enum):
    TRITON = "TRITON"
    AITER = "AITER"


class TritonExperts:
    pass


class AiterExperts:
    pass


class Fp8MoEMethod:
    def __init__(self, backend):
        self.fp8_backend = backend
        self.experts_cls = TritonExperts if backend is Backend.TRITON else AiterExperts
        self.moe_kernel = NS(fused_experts=self.experts_cls())


class Param(FakeT):
    def __init__(self, shape, dtype="torch.float8_e4m3fnuz", shuffled=False):
        st, acc = [], 1
        for x in reversed(shape):
            st.append(acc)
            acc *= x
        super().__init__(dtype, shape, st[::-1], 1 if "float8" in dtype else 2)
        if shuffled:
            self.is_shuffled = True


def layer(backend=Backend.TRITON, shuffled=False, kv=None, aiter_flag=None, num_spec=None):
    experts = NS(quant_method=Fp8MoEMethod(backend))
    if aiter_flag is not None:
        experts.rocm_aiter_fmoe_enabled = aiter_flag
    experts._parameters = {"w13_weight": Param([288, 1024, 4096], shuffled=shuffled),
                           "w2_weight": Param([288, 4096, 512], shuffled=shuffled)}
    experts.w13_weight = experts._parameters["w13_weight"]
    gate = NS(weight=Param([288, 4096], "torch.bfloat16"))
    attn = NS(kv_cache=kv if kv is not None else states())
    if num_spec is not None:
        attn.num_spec = num_spec
    return NS(self_attn=attn,
              mlp=NS(experts=NS(routed_experts=experts), gate=gate), layer_id=4)


class SpanBackendBase(GuardBase):
    def ks(self, caches=(STATE,), env=None, backends=True, state_layouts=None, weights=True, ws="ws", meta_extra=None,
           backends_facts=None, probes=None):
        ws = os.path.join(self.d, ws)
        shutil.rmtree(ws, ignore_errors=True)
        meta = dict({"framework": VLLM_FW}, **(meta_extra or {}))
        if env:
            meta["regime"] = {"env": env}
        _w(os.path.join(ws, "meta.json"), meta)
        _w(os.path.join(ws, "facts", "kv.json"), {"caches": list(caches)})
        if weights:
            idx = dict(WEIGHTS)
            if backends:
                idx.update(backends=backends_facts or G.layer_backends(layer()), backends_complete=True)
                if probes:
                    idx["backends_probes"] = probes
            _w(os.path.join(ws, "layer_weights", "rank0.json"), idx)
        c = os.path.join(self.d, "contract")
        _w(os.path.join(c, "stages.json"), {"layer_kind": "kda_moe", "stages": [
            {"id": "experts_ar", "inputs": [], "outputs": [], "weights": [W13, "mlp.gate.weight"]}]})
        ks = os.path.join(ws, "kernel_src")
        os.makedirs(ks, exist_ok=True)
        FG.write_kv_layout(ws, c)
        doc = FG.guard_doc(ws, c, ks, state_layouts=state_layouts)
        _w(os.path.join(ks, FG.GUARD_FILE), doc)
        G.reset()
        self.installed(VLLM_FW["version"])
        return ks, doc


class SpanSpec(SpanBackendBase):
    def test_spec_states_the_span_apart_from_the_page(self):
        _, doc = self.ks(caches=[dict(STATE, state_layout=LAYOUT)])
        s = doc["tensors"]["self_attn"]
        self.assertEqual(s["span"]["bytes"], SPAN)
        self.assertEqual(s["span"]["from"], "self_attn.kv_cache")
        self.assertEqual([x["offset"] for x in s["span"]["states"]], [0, CONV])
        self.assertEqual((s["min_stride0"], s["tail_shape"]), (SPAN, [1, 1, SPAN]))

    def test_state_layout_override_and_bad_layout(self):
        _, doc = self.ks(state_layouts={"self_attn": LAYOUT})
        self.assertEqual(doc["tensors"]["self_attn"]["span"]["source"], "--state-layout")
        bad = [dict(LAYOUT[0], offset=8), LAYOUT[1]]
        _, doc = self.ks(state_layouts={"self_attn": bad})
        self.assertNotIn("span", doc["tensors"]["self_attn"])
        self.assertTrue(any("does not start the page" in p for p in doc["span_problems"]))


class SpanAdmit(SpanBackendBase):
    def run_admit(self, ks, tensor, kv):
        return self.admit(ks, {"self_attn": tensor}, owner=layer(kv=kv))

    def test_padded_page_admitted_whole_page_or_span_view(self):
        ks, _ = self.ks(caches=[dict(STATE, state_layout=LAYOUT)])
        for t in (raw(page=PADDED), raw(page=PADDED, last=SPAN), raw()):     # delivered view, span view, unpadded
            G.reset()
            ok, err = self.run_admit(ks, t, states(page=PADDED if t.stride()[0] == PADDED else SPAN))
            self.assertTrue(ok, err)
            self.assertEqual(self.engaged[0]["event"], "engaged")

    def test_padded_page_wrong_inpage_layout_refused(self):
        ks, _ = self.ks(caches=[dict(STATE, state_layout=LAYOUT)])
        for kv, needle in ((states(page=PADDED, rec_off=CONV + 4096), "at byte 40960 of the page, built for 36864"),
                           (states(page=PADDED, conv_shape=(4, 6144)), "shape [7, 4, 6144]"),
                           (states(page=PADDED, rec_dtype="torch.bfloat16"), "dtype torch.bfloat16"),
                           (states(page=SPAN), "page stride 1085440 B != the state page's 13415424 B"),
                           (states(page=PADDED)[:1], "the kernel was built for 2 state view(s)")):
            G.reset()
            ok, err = self.run_admit(ks, raw(page=PADDED), kv)
            self.assertFalse(ok)
            self.assertEqual(self.engaged[0]["category"], "layout")
            self.assertIn(needle, self.engaged[0]["reason"])

    def test_page_smaller_than_span_or_view_past_page_refused(self):
        ks, _ = self.ks(caches=[dict(STATE, state_layout=LAYOUT)])
        small = SPAN - 4096
        for t, kv in ((raw(page=small), states(page=small)), (raw(page=PADDED, last=PADDED + 16), states(page=PADDED))):
            G.reset()
            ok, _ = self.run_admit(ks, t, kv)
            self.assertFalse(ok)
            self.assertEqual(self.engaged[0]["category"], "layout")

    def test_old_guard_json_unchanged(self):
        ks, doc = self.ks()           # facts without state_layout: the pre-span spec
        self.assertNotIn("span", doc["tensors"]["self_attn"])
        ok, err = self.run_admit(ks, raw(), states())
        self.assertTrue(ok, err)
        G.reset()
        ok, _ = self.run_admit(ks, raw(page=PADDED), states(page=PADDED))
        self.assertFalse(ok)          # as before: the whole padded page is not the frozen page
        self.assertIn("shape [7, 1, 1, 13415424]", self.engaged[0]["reason"])

    def test_old_guard_json_file_without_new_keys(self):
        ks, doc = self.ks(backends=False)
        doc = {k: v for k, v in doc.items() if k not in ("backends", "backends_source", "unchecked")}
        _w(os.path.join(ks, FG.GUARD_FILE), doc)
        G.reset()
        ok, err = self.run_admit(ks, raw(), states())
        self.assertTrue(ok, err)
        # an old spec still admits; its engagement line says the backend was NOT checked
        self.assertEqual(self.engaged[0]["backend"], "undeclared")
        self.assertEqual(list(self.engaged[0]), list(G.ENGAGE_KEYS))

    def test_whole_page_view_past_the_storage_gets_a_hint(self):
        ks, _ = self.ks(caches=[dict(STATE, state_layout=LAYOUT)])

        def tensors():
            raise RuntimeError("setStorage: sizes [7342, 1, 1, 13415424] ... are out of bounds for storage of size 9")
        ok, _ = self.admit(ks, tensors, owner=layer())
        self.assertFalse(ok)
        self.assertIn("state_page_view", self.engaged[0]["reason"])

    def test_state_page_view_helper(self):
        try:
            import torch
        except ImportError:
            self.skipTest("no torch")
        page = 4096 + 96 + 64
        flat = torch.zeros(5 * page + 128, dtype=torch.int8)[128:]
        pages = flat.view(5, 1, 1, page).squeeze(1).squeeze(1)
        conv = pages[:, :96].view(torch.bfloat16).view(-1, 3, 16)
        rec = pages[:, 96:96 + 4096].view(torch.float32).view(-1, 4, 16, 16)
        v = G.state_page_view((conv, rec), 96 + 4096)
        self.assertEqual((tuple(v.shape), v.stride(), v.data_ptr()), ((5, 1, 1, 4192), (page, 4192, 4192, 1),
                                                                         conv.data_ptr()))
        self.assertEqual(G.state_layout((conv, rec)),
                         [{"dtype": "torch.bfloat16", "shape": [3, 16], "offset": 0, "bytes": 96},
                          {"dtype": "torch.float32", "shape": [4, 16, 16], "offset": 96, "bytes": 4096}])
        with self.assertRaises(G.GuardRefusal):
            G.state_page_view((conv, rec), page + 1)


class BackendAdmit(SpanBackendBase):
    def test_spec_records_the_weight_modules_backends(self):
        _, doc = self.ks()
        self.assertEqual(sorted(doc["backends"]), ["mlp.experts.routed_experts", "mlp.gate"])
        self.assertEqual(doc["backends"]["mlp.experts.routed_experts"]["quant_method.fp8_backend"], "TRITON")
        self.assertEqual(doc["backends"]["mlp.gate"], {})
        _, doc = self.ks(backends=False)          # a task captured before backends: not declared, not checked
        self.assertNotIn("backends", doc)

    def test_match_admitted_mismatch_refused_backend(self):
        ks, _ = self.ks()
        ok, err = self.admit(ks, {"self_attn": raw()}, owner=layer())
        self.assertTrue(ok, err)
        self.assertEqual(self.engaged[0]["backend"], "ok")
        for owner, needles in ((layer(Backend.AITER, shuffled=True),
                                ["quant_method.fp8_backend 'AITER', built for 'TRITON'",
                                 "w13_weight.is_shuffled True, built for None"]),
                               (layer(shuffled=True), ["w2_weight.is_shuffled True, built for None"])):
            G.reset()
            ok, err = self.admit(ks, {"self_attn": raw()}, owner=owner)
            self.assertFalse(ok)
            e = self.engaged[0]
            self.assertEqual((e["event"], e["category"], e["fallback"]), ("refused", "backend", "native"))
            self.assertTrue(e["reason"].startswith("backend: "), e["reason"])
            for n in needles:
                self.assertIn(n, e["backend"])
            self.assertIn("[mk_guard] REFUSED backend", err)

    def test_backends_override_for_an_old_task(self):
        ws_ks, _ = self.ks(backends=False)
        ws = os.path.dirname(ws_ks)
        doc = FG.guard_doc(ws, os.path.join(self.d, "contract"), ws_ks, backends=G.layer_backends(layer()))
        self.assertEqual(doc["backends"]["mlp.experts.routed_experts"]["quant_method"], "Fp8MoEMethod")
        self.assertIn("--backends", doc["backends_source"])

    def test_capture_probe_equals_guard_probe(self):
        import layer_capture as LC
        for k in ("BACKEND_QM_PROBES", "BACKEND_MODULE_FLAGS", "BACKEND_TENSOR_FLAGS"):
            self.assertEqual(getattr(LC, k), getattr(G, k))
        for owner in (layer(), layer(Backend.AITER, shuffled=True)):
            self.assertEqual(LC.layer_backends(owner), G.layer_backends(owner))
        self.assertEqual(LC.state_layout(states()), G.state_layout(states()))


class ProbeSets(SpanBackendBase):
    def test_older_record_probed_with_its_own_set(self):
        # recorded without backends_probes (the first set): a module flag added later is not a difference
        ks, doc = self.ks()
        self.assertEqual(doc["backends_probes"], G.BACKEND_PROBES_V1)
        ok, err = self.admit(ks, {"self_attn": raw()}, owner=layer(aiter_flag=False))
        self.assertTrue(ok, err)

    def test_rocm_aiter_fmoe_flag_refuses(self):
        facts = G.layer_backends(layer(aiter_flag=False))
        self.assertIs(facts["mlp.experts.routed_experts"]["rocm_aiter_fmoe_enabled"], False)
        ks, doc = self.ks(backends_facts=facts, probes=G.BACKEND_PROBES)
        self.assertEqual(doc["backends_probes"], G.BACKEND_PROBES)
        ok, err = self.admit(ks, {"self_attn": raw()}, owner=layer(aiter_flag=False))
        self.assertTrue(ok, err)
        G.reset()
        ok, _ = self.admit(ks, {"self_attn": raw()}, owner=layer(aiter_flag=True))
        self.assertFalse(ok)
        self.assertEqual(self.engaged[0]["category"], "backend")
        self.assertIn("rocm_aiter_fmoe_enabled True, built for False", self.engaged[0]["reason"])

    def test_backend_record_file_carries_its_probes(self):
        ks, _ = self.ks(backends=False)
        rec = G.backend_record(layer(aiter_flag=False))
        doc = FG.guard_doc(os.path.dirname(ks), os.path.join(self.d, "contract"), ks, backends=rec)
        self.assertEqual(doc["backends_probes"], G.BACKEND_PROBES)
        self.assertIn("rocm_aiter_fmoe_enabled", doc["backends"]["mlp.experts.routed_experts"])

    def test_only_quant_method_is_reported_unidentified(self):
        facts = {"mlp.experts.routed_experts": {"quant_method": "Fp8MoEMethod"}, "mlp.gate": {}}
        _, doc = self.ks(backends_facts=facts)
        self.assertEqual(doc["backends_unidentified"], ["mlp.experts.routed_experts"])
        w = FG.backend_warnings(len(doc["backends"]), doc["backends_unidentified"])
        self.assertTrue(any("not told apart" in x for x in w), w)
        self.assertTrue(any("declares no backends" in x for x in FG.backend_warnings(None, None)))
        _, doc = self.ks()
        self.assertNotIn("backends_unidentified", doc)


class GateRecord(unittest.TestCase):
    def test_backend_refusal_in_the_gate_is_a_problem(self):
        eng = {"legs": {"cand": {"verdict": "refused", "categories": ["backend"],
                                 "reasons": ["backend: mlp.experts.routed_experts: quant_method.fp8_backend ..."]}},
               "logs": {"verdict": "no_line", "categories": [], "reasons": []}, "verdict": "refused"}
        p = FG.backend_gate_problems(eng)
        self.assertEqual(len(p), 1)
        self.assertIn("fp8_backend", p[0])
        eng["legs"]["cand"]["categories"] = ["layout"]
        self.assertEqual(FG.backend_gate_problems(eng), [])
        self.assertEqual(FG.backend_gate_problems(None), [])


class TopkDeclared:
    MK_TOPK_ORDER_INDEPENDENT = True


class MoeTopkOrder(SpanBackendBase):
    ENV = {"VLLM_ROCM_USE_AITER_MOE": "0", "MK_SORTED_MOE_TOPK": "1"}

    def test_recorded_only_with_the_env(self):
        _, doc = self.ks(env=self.ENV)
        self.assertEqual(doc["moe_topk_order"]["validated_on"], "sorted")
        self.assertNotIn("Accepted", doc["moe_topk_order"]["why"])
        _, doc = self.ks(env={"VLLM_ROCM_USE_AITER_MOE": "0"})
        self.assertNotIn("moe_topk_order", doc)

    def test_unsorted_server_refused_unless_declared_or_sorted(self):
        import types
        from unittest import mock
        ks, _ = self.ks(env=self.ENV)
        with mock.patch.dict(sys.modules, {G.MOE_TOPK_ROUTER: types.SimpleNamespace(envs=types.SimpleNamespace(
                VLLM_BATCH_INVARIANT=False))}):
            ok, _ = self.admit(ks, {"self_attn": raw()}, owner=layer())
            self.assertFalse(ok)
            self.assertEqual(self.engaged[0]["category"], "backend")
            self.assertIn("moe_topk_order", self.engaged[0]["reason"])
            G.reset()
            owner = layer()
            owner.__class__ = type("Adapter", (NS, TopkDeclared), {})
            ok, err = self.admit(ks, {"self_attn": raw()}, owner=owner)
            self.assertTrue(ok, err)
            self.assertEqual(G.status()["decisions"][-1]["moe_topk_order"], "declared")
        for router in (types.SimpleNamespace(_mk_sorted_topk=True),
                       types.SimpleNamespace(envs=types.SimpleNamespace(VLLM_BATCH_INVARIANT=True))):
            G.reset()
            with mock.patch.dict(sys.modules, {G.MOE_TOPK_ROUTER: router}):
                ok, err = self.admit(ks, {"self_attn": raw()}, owner=layer())
            self.assertTrue(ok, err)
            self.assertEqual(G.status()["decisions"][-1]["moe_topk_order"], "sorted")


class Retrofit(SpanBackendBase):
    def test_retrofit_backends_and_state_layout_files(self):
        ks, _ = self.ks(backends=False)
        ws = os.path.dirname(ks)
        src = os.path.join(self.d, "src")
        os.makedirs(src)
        with open(os.path.join(src, "mk_adapter.py"), "w") as fh:
            fh.write("X = 1\n")
        bf, sf = os.path.join(self.d, "b.json"), os.path.join(self.d, "s.json")
        _w(bf, G.layer_backends(layer()))
        _w(sf, {"self_attn": LAYOUT})
        out = os.path.join(self.d, "out", "kernel_src")
        r = GR.retrofit(src, ws, out, os.path.join(self.d, "contract"), backends=bf, state_layouts=sf)
        self.assertTrue(r["ok"], r["problems"])
        with open(os.path.join(out, FG.GUARD_FILE)) as fh:
            doc = json.load(fh)
        self.assertEqual(doc["tensors"]["self_attn"]["span"]["bytes"], SPAN)
        self.assertIn("mlp.experts.routed_experts", doc["backends"])
        r = GR.retrofit(src, ws, out, os.path.join(self.d, "contract"), force=True, backends=os.path.join(
            tempfile.gettempdir(), "mk_no_such_backends.json"))
        self.assertFalse(r["ok"])

    def _src(self):
        src = os.path.join(self.d, "src")
        os.makedirs(src, exist_ok=True)
        with open(os.path.join(src, "mk_adapter.py"), "w") as fh:
            fh.write("X = 1\n")
        return src

    def test_retrofit_of_a_handback_updates_support_and_admits(self):
        ks, old = self.ks(backends=False)       # the delivered handback: pre-span spec, support.json in step
        hb = os.path.join(self.d, "hb")
        out = os.path.join(hb, "kernel_src")
        sup = {"framework": old["framework"], "kv_layout": dict(FG._json(os.path.join(ks, FG.KV_LAYOUT_FILE)) or {},
                                                                 runtime_check=old["tensors"])}
        sup["kv_layout"].pop("why", None)
        os.makedirs(hb)
        _w(os.path.join(hb, "support.json"), sup)
        shutil.copy(os.path.join(ks, FG.KV_LAYOUT_FILE), self._src())
        sf = os.path.join(self.d, "s.json")
        _w(sf, {"self_attn": LAYOUT})
        r = GR.retrofit(self._src(), os.path.dirname(ks), out, os.path.join(self.d, "contract"), state_layouts=sf,
                        backends=None)
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual(r["support_updated"], os.path.join(hb, "support.json"))
        self.assertTrue(any("declares no backends" in w for w in r["backend_warnings"]), r)
        G.reset()
        self.assertEqual(G.load_spec(out)["problems"], [])
        ok, err = self.admit(out, {"self_attn": raw(page=PADDED, last=SPAN)}, owner=layer(kv=states(page=PADDED)))
        self.assertTrue(ok, err)

    def test_retrofit_two_tasks_variants_with_their_own_span(self):
        conv3 = 6 * 6144 * 2
        span3 = conv3 + REC
        lay3 = [dict(LAYOUT[0], shape=[6, 6144], bytes=conv3), dict(LAYOUT[1], offset=conv3)]
        dks, _ = self.ks(ws="dec")
        vks, _ = self.ks(ws="ver", caches=[dict(STATE, page_shape=[1, 1, span3], block_size=span3,
                                                entries_per_block=span3)],
                         meta_extra={"verify": {"k": 3, "reqs": [1]}})
        s0, s3 = os.path.join(self.d, "s0.json"), os.path.join(self.d, "s3.json")
        _w(s0, {"self_attn": LAYOUT})
        _w(s3, {"self_attn": lay3})
        out = os.path.join(self.d, "out2", "kernel_src")
        r = GR.retrofit(self._src(), [os.path.dirname(dks), os.path.dirname(vks)], out,
                        os.path.join(self.d, "contract"), state_layouts=[s0, s3])
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual(r["variants"], ["decode", "target_verify_k3"])
        doc = FG._json(os.path.join(out, FG.GUARD_FILE))
        self.assertEqual(doc["variants"][0]["tensors"]["self_attn"]["span"]["bytes"], span3)
        self.assertIn("backends", doc)
        for kv, spans, ns in ((states(page=PADDED), SPAN, 0),
                              (states(page=PADDED, conv_shape=(6, 6144), rec_off=conv3), span3, 3)):
            G.reset()
            ok, err = self.admit(out, {"self_attn": raw(page=PADDED, last=spans)}, owner=layer(kv=kv, num_spec=ns))
            self.assertTrue(ok, err)
        G.reset()       # a k3 page under the decode deployment: refused
        ok, _ = self.admit(out, {"self_attn": raw(page=PADDED, last=span3)},
                           owner=layer(kv=states(page=PADDED, conv_shape=(6, 6144), rec_off=conv3), num_spec=0))
        self.assertFalse(ok)
        # guard-variants (fuse_gate) takes the same per-task options
        r = FG.guard_variants(out, [os.path.dirname(dks), os.path.dirname(vks)], os.path.join(self.d, "contract"),
                              state_layouts=[{"self_attn": LAYOUT}, {"self_attn": lay3}])
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual(FG._json(os.path.join(out, FG.GUARD_FILE))["variants"][0]["tensors"]["self_attn"]["span"]
                         ["bytes"], span3)


if __name__ == "__main__":
    unittest.main()
