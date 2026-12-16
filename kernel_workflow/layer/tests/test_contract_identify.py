"""W2 (robust2): knowledge-table recognition drift -- ``table_unresolved`` detection in the draft, the run-local
``contract_stage.py identify`` (C/run_aliases.json + C/identify_report.json only) and the draft's consumption of
the aliases. CPU only; no torch needed.

Fixtures (``fixtures/w2_tables``, JSON metadata only, never tensors): the DeepSeek-V4-Flash csa_moe UT-lite task
frozen on the old vLLM image (``dsv4_old``, ver_robust tmp_v1) and on the new one (``dsv4_new``, ver_robust
n2_e1): meta.json, layer_weights/{rank0,ctor}.json, reference_io/rank0.json, facts/capture_summary.json, and the
model's config.json. The framework source is a tiny fake tree written per test (the class / def names the backend
tables cite), so the capability probes are deterministic and no installed package is read."""

import contextlib
import hashlib
import io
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

import contract_aliases as CA  # noqa: E402
import contract_draft as CD  # noqa: E402
import contract_identify as CI  # noqa: E402
import contract_stage as CS  # noqa: E402

FIX = os.path.join(_HERE, "fixtures", "w2_tables")
SIX = ("stages.json", "draft_stages.json", "ref_stages.py", "draft_ref_stages.py", "native_sources.json",
       "draft_report.json")

# the fake framework tree: the classes the MoE tables' ``identify`` blocks cite, the DSv4 indexer file with the
# renamed (public) helper, and the moved wk_weights_proj assignment
FAKE_SRC_NEW = {
    "vllm/__init__.py": "",
    "vllm/model_executor/layers/fused_moe/experts/gpt_oss_triton_kernels_moe.py":
        "class BaseOAITritonExperts:\n    pass\n\n\nclass UnfusedOAITritonExperts(BaseOAITritonExperts):\n    pass\n",
    "vllm/model_executor/layers/fused_moe/router/fused_topk_bias_router.py": "class FusedTopKBiasRouter:\n    pass\n",
    "vllm/model_executor/layers/fused_moe/experts/aiter_mxfp4_w4a16_moe.py":
        "class AiterW4A16ExpertsMonolithic:\n    pass\n",
    "vllm/models/deepseek_v4/attention.py": (
        "def fill_short_context_topk_indices(x):\n    return x\n\n\n"
        "class DeepseekV4Attention:\n    def _sparse_indexer_and_attn(self):\n        pass\n\n\n"
        "class DeepseekV4Indexer:\n    def forward(self):\n        pass\n\n    def _q_rope_quant(self):\n        pass\n\n"
        "    def _wq_b_proj(self):\n        pass\n"),
    "vllm/model_executor/layers/sparse_attn_indexer.py":
        "def init_indexer_wk_weights_proj(indexer, fused):\n    indexer.wk_weights_proj = fused\n",
    # the layer's model source as far as the MoE facts read it (contract_draft via model_source: the MoE
    # constructor's keywords; abridged from vllm/models/deepseek_v4/amd/model.py of the new image)
    "vllm/models/__init__.py": "",
    "vllm/models/deepseek_v4/__init__.py": "",
    "vllm/models/deepseek_v4/amd/__init__.py": "",
    "vllm/models/deepseek_v4/amd/model.py": (
        "import torch\nfrom torch import nn\n\n\n"
        "class DeepseekV4MoE(nn.Module):\n"
        "    def __init__(self, vllm_config, prefix=''):\n"
        "        super().__init__()\n"
        "        config = vllm_config.model_config.hf_config\n"
        "        self.routed_scaling_factor = getattr(config, 'routed_scaling_factor', 1.0)\n"
        "        self.swiglu_limit = config.swiglu_limit\n"
        "        self.scoring_func = getattr(config, 'scoring_func', 'sqrtsoftplus')\n"
        "        self.gate = GateLinear(input_size=config.hidden_size, output_size=config.n_routed_experts, bias=False,\n"
        "                               out_dtype=torch.float32, prefix=f'{prefix}.gate')\n"
        "        self.experts = FusedMoEFactory(\n"
        "            gate=self.gate, num_experts=config.n_routed_experts, top_k=config.num_experts_per_tok,\n"
        "            hidden_size=config.hidden_size, intermediate_size=config.moe_intermediate_size,\n"
        "            renormalize=config.norm_topk_prob, prefix=f'{prefix}.experts', scoring_func=self.scoring_func,\n"
        "            routed_scaling_factor=self.routed_scaling_factor, swiglu_limit=self.swiglu_limit,\n"
        "            router_logits_dtype=torch.float32)\n\n\n"
        "class DeepseekV4DecoderLayer(nn.Module):\n"
        "    def __init__(self, vllm_config, prefix):\n"
        "        super().__init__()\n"
        "        self.ffn = DeepseekV4MoE(vllm_config, prefix=f'{prefix}.ffn')\n\n"
        "    def forward(self, x):\n"
        "        return self.ffn(x)\n"),
}


def _write_tree(root, files):
    for rel, text in files.items():
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as fh:
            fh.write(text)


def _task(work, name):
    """A copy of fixture task ``name`` whose meta.model_path is the fixture model dir."""
    t = os.path.join(work, name)
    shutil.copytree(os.path.join(FIX, name), t)
    p = os.path.join(t, "meta.json")
    meta = json.load(open(p))
    meta["model_path"] = os.path.join(FIX, "model")
    with open(p, "w") as fh:
        json.dump(meta, fh, indent=1)
    return t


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


LAYER = os.path.dirname(_HERE)


def _pycache_files():
    """Every file under a ``__pycache__`` dir of the layer tree outside knowledge/ (knowledge/ is hashed), and
    those dirs."""
    files, dirs = set(), set()
    for root, ds, fs in os.walk(LAYER):
        if os.path.realpath(root) == os.path.realpath(KNOWLEDGE):
            ds[:] = []
            continue
        if os.path.basename(root) == "__pycache__":
            dirs.add(root)
            files.update(os.path.join(root, f) for f in fs)
    return files, dirs


@contextlib.contextmanager
def no_new_pycache():
    """The subprocesses below run WITHOUT PYTHONDONTWRITEBYTECODE (so a .pyc under knowledge/ would show); the
    bytecode they leave elsewhere in the tree (scripts/__pycache__, root-owned in a root container) is removed
    afterwards: the tree's __pycache__ files are as before."""
    files, dirs = _pycache_files()
    try:
        yield
    finally:
        now_files, now_dirs = _pycache_files()
        for f in sorted(now_files - files):
            with contextlib.suppress(OSError):
                os.remove(f)
        for d in sorted(now_dirs - dirs, reverse=True):
            with contextlib.suppress(OSError):
                os.rmdir(d)


class _Env(unittest.TestCase):
    """A temp dir, the fake framework source (also MK_VLLM_SRC: the model source), no installed package."""

    def setUp(self):
        self.work = tempfile.mkdtemp(prefix="w2_")
        self.src = os.path.join(self.work, "fwsrc")
        _write_tree(self.src, FAKE_SRC_NEW)
        env = {k: v for k, v in os.environ.items() if k != CD.IMAGE_DIGEST_ENV}
        env["MK_VLLM_SRC"] = self.src
        self._patches = [mock.patch.dict(os.environ, env, clear=True),
                         mock.patch.object(CD, "_installed_version", lambda dist: None),
                         mock.patch.object(CD, "_image_package", lambda pkg: None),
                         mock.patch.object(CD, "source_roots", lambda: {"vllm": os.path.join(self.src, "vllm")})]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in reversed(self._patches):
            p.stop()
        shutil.rmtree(self.work, ignore_errors=True)

    def draft(self, task, out):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            r = CD.draft(task, out)
        return r, err.getvalue()


def _stage(out, sid):
    return next(s for s in json.load(open(os.path.join(out, "stages.json")))["stages"] if s["id"] == sid)


# ---------------------------------------------------------------------------------------------------------------
# detection
# ---------------------------------------------------------------------------------------------------------------

class DetectionTest(_Env):
    def test_new_image_task(self):
        """n2_e1: router / experts_ar dropped (no MoE log, why log), shared_gate_up structure flip, the indexer's
        renamed helper (symbol); the attention stage (table pinned in native, template null) is not reported."""
        out = os.path.join(self.work, "c")
        r, err = self.draft(_task(self.work, "dsv4_new"), out)
        doc = json.load(open(os.path.join(out, CI.TABLE_UNRESOLVED)))
        es = {(e["stage"], e["why"]): e for e in doc["entries"] if e["why"] != "symbol"}
        self.assertEqual(sorted(es), [("experts_ar", "log"), ("router", "log"), ("shared_gate_up", "structure")])
        moe = es[("router", "log")]
        self.assertEqual((moe["op"], moe["expected"]), ("router_topk", "$moe_backend_path"))
        self.assertIn("triton_unfused_mxfp4_moe", moe["candidates"])
        self.assertIsNone(moe["evidence"]["moe_raw"])
        st = es[("shared_gate_up", "structure")]
        self.assertEqual(st["candidates"], ["vllm/fp8_block_linear", "vllm/fp8_bpreshuffle_linear"])
        self.assertEqual(st["evidence"]["override"], {"shared_gate_up_repacked": True,
                                                      "shared_gate_up_scale": "ffn.shared_experts._gateup_scale"})
        self.assertFalse(st["evidence"]["selected"]["resolve_ok"])
        # the fake source holds only some cited names: pick the indexer entry (its one missing name is the renamed one)
        sy = [e for e in doc["entries"] if e["why"] == "symbol"
              and "_fill_short_context_topk_indices" in e["evidence"]["missing"]]
        self.assertEqual(len(sy), 1)
        self.assertEqual((sy[0]["stage"], sy[0]["evidence"]["missing"], sy[0]["candidates"]),
                         ("attn", ["_fill_short_context_topk_indices"], ["fill_short_context_topk_indices"]))
        self.assertEqual(sy[0]["expected"], "vllm/dsv4_compressor_indexer:index_topk native_sources")
        self.assertNotIn("attn", [e["stage"] for e in doc["entries"] if e["why"] != "symbol"])
        # output channels: the file, one stderr line, the result key; never draft_report.json
        self.assertNotIn("table_unresolved", json.load(open(os.path.join(out, "draft_report.json"))))
        self.assertEqual(len([ln for ln in err.splitlines() if "TABLE_UNRESOLVED" in ln]), 1)
        self.assertIn(f"[contract_draft] TABLE_UNRESOLVED n={len(doc['entries'])}:", err)
        self.assertEqual(len(r["table_unresolved"]), len(doc["entries"]))
        self.assertEqual(set(r["table_unresolved"][0]), {"stage", "op", "expected", "candidates", "why"})

    def test_old_image_task(self):
        """The old image's task has the same null MoE table (no regime / log), but no structure flip."""
        out = os.path.join(self.work, "c")
        with mock.patch.object(CD, "source_roots", lambda: {}):
            r, _ = self.draft(_task(self.work, "dsv4_old"), out)
        es = sorted((e["stage"], e["why"]) for e in json.load(open(os.path.join(out, CI.TABLE_UNRESOLVED)))["entries"])
        self.assertEqual(es, [("experts_ar", "log"), ("router", "log")])

    def test_tensor_drift_after_the_backend_is_known(self):
        """With the MoE backend known but not the tensor rename, experts_ar reports why tensor with the
        ``_triton`` storage tensors as the best candidates; the router resolves."""
        task = _task(self.work, "dsv4_new")
        out = os.path.join(self.work, "c")
        os.makedirs(out)
        with open(os.path.join(out, CI.RUN_ALIASES), "w") as fh:
            json.dump({"schema": CI.SCHEMA, "moe_raw": "TRITON_UNFUSED"}, fh)
        self.draft(task, out)
        es = {(e["stage"], e["why"]): e for e in json.load(open(os.path.join(out, CI.TABLE_UNRESOLVED)))["entries"]}
        self.assertNotIn(("router", "log"), es)
        t = es[("experts_ar", "tensor")]
        self.assertEqual(t["expected"], "vllm/triton_unfused_mxfp4_moe")
        ranked = t["evidence"]["ranked"]["weight tensor mlp.experts:w13_weight.storage.data"]
        self.assertEqual(ranked[0]["path"], "ffn.experts.routed_experts|w13_weight_triton.storage.data")
        self.assertEqual(ranked[0]["own_param"], "ffn.experts.routed_experts.w13_weight")
        self.assertEqual(_stage(out, "router")["template"]["backend"], "vllm/triton_unfused_mxfp4_moe")
        self.assertIsNone(_stage(out, "experts_ar")["template"])

    def test_symbolic_backend_empty_and_missing_table(self):
        st = {"id": "attn", "template": {"op": "decode_attention", "backend": "$attn_backend_path"}}
        recipe = {"id": "r", "stages": [st]}
        for raw, why in ((None, "log"), ("FOO_ATTN", "alias")):
            facts = dict(CD.FACT_DEFAULTS, attn_backend_path="", attn_raw=raw, backend_lines=[])
            report = {"resolve_notes": [], "resolve_errors": []}
            filled = CD._subst(json.loads(json.dumps(st)), facts)
            filled["template"] = CD._fill_template(filled, facts, report)
            self.assertIsNone(filled["template"])
            CD._template_unresolved(recipe, st, filled, facts, report, 0)
            e = report["table_unresolved"][0]
            self.assertEqual((e["why"], e["expected"]), (why, "$attn_backend_path"))
            self.assertEqual(tuple(e["candidates"]), CD._SYMBOLIC_BACKENDS["$attn_backend_path"])
        st2 = {"id": "x", "template": {"op": "linear", "backend": "vllm/no_such_table"}}
        facts = dict(CD.FACT_DEFAULTS)
        report = {"resolve_notes": [], "resolve_errors": []}
        filled = CD._subst(json.loads(json.dumps(st2)), facts)
        filled["template"] = CD._fill_template(filled, facts, report)
        CD._template_unresolved({"stages": [st2]}, st2, filled, facts, report, 0)
        self.assertEqual([(e["why"], e["expected"]) for e in report["table_unresolved"]],
                         [("alias", "vllm/no_such_table")])
        # a recipe that pins another framework's table is not drift
        st3 = {"id": "y", "template": {"op": "linear", "backend": "sglang/sgl_fp8_block_linear"}}
        report = {"resolve_notes": [], "resolve_errors": []}
        filled = CD._subst(json.loads(json.dumps(st3)), facts)
        filled["template"] = CD._fill_template(filled, facts, report)
        CD._template_unresolved({"stages": [st3]}, st3, filled, facts, report, 0)
        self.assertNotIn("table_unresolved", report)


class HelpersTest(unittest.TestCase):
    def test_symbols(self):
        text = "def fill_x(a):\n    pass\n\nclass Foo:\n    def _bar_baz(self):\n        pass\n"
        self.assertEqual(CI.nearest_defs("_fill_x", text), ["fill_x"])
        self.assertEqual(CI.nearest_defs("bar_baz", text), ["_bar_baz"])
        self.assertEqual(CI.nearest_defs("_bar_bax", text), ["_bar_baz"])
        self.assertEqual(CI.nearest_defs("zzz", text), [])
        self.assertEqual(CI.missing_symbol_names("Foo._bar_baz, _fill_x", text), ["_fill_x"])
        self.assertEqual(CI.missing_symbol_names("Foo._bar_baz", text), [])
        ra = {"symbol": {"vllm/models/a.py": {"_fill_x": "fill_x"}}}
        sym, applied = CI.alias_symbol("A.f, _fill_x, _fill_x_more", ra, cited="vllm/models/a.py")
        self.assertEqual((sym, applied), ("A.f, fill_x, _fill_x_more", {"_fill_x": "fill_x"}))
        self.assertEqual(CI.alias_symbol("A.f", None), ("A.f", {}))
        # keyed by the cited file: the same name cited from another file / table is left alone
        self.assertEqual(CI.alias_symbol("_fill_x", ra, cited="vllm/models/b.py"), ("_fill_x", {}))
        self.assertEqual(CI.alias_symbol("_fill_x", ra), ("_fill_x", {}))
        # an entry without a citation (written by hand): its absolute file must end with the cited path
        self.assertEqual(CI.alias_symbol("_fill_x", ra, file="/site/vllm/models/a.py")[0], "fill_x")
        self.assertEqual(CI.alias_symbol("_fill_x", ra, file="/site/vllm/models/b.py")[0], "_fill_x")
        self.assertEqual(CI.alias_symbol("_fill_x", ra, file="/site/xvllm/models/a.py")[0], "_fill_x")
        # an external citation keys by its path part
        ext = {"symbol": {"aiter 0.1:aiter/ops/k.py:10-20": {"_k": "k"}}}
        self.assertEqual(CI.alias_symbol("_k", ext, file="/site/aiter/ops/k.py")[0], "k")
        self.assertEqual(CI.alias_symbol("_k", ext, cited="aiter 0.1:aiter/ops/k.py:10-20")[0], "k")
        # a flat {old: new} map (no file key) applies nowhere
        self.assertEqual(CI.alias_symbol("_fill_x", {"symbol": {"_fill_x": "fill_x"}}, file="/a.py"), ("_fill_x", {}))

    def test_shared_gate_up_probe_needs_is_shuffled(self):
        """The probe fires only when the index flags the weight B-preshuffled; an index without
        ``tensor_attrs.is_shuffled`` (or without the weight in it) proves nothing."""
        w = "ffn.shared_experts.gate_up_proj.weight"
        facts = {"shared_gate_up_repacked": False, "all_names": [w, "ffn.shared_experts.gate_up_proj.weight_scale_inv"],
                 "weight_index": {w: [[2, 2], "fp8", [2, 1]],
                                  "ffn.shared_experts.gate_up_proj.weight_scale_inv": [[1, 1], "float32", [1, 1]],
                                  "ffn.shared_experts._gateup_scale": [[1, 1], "float32", [1, 1]]},
                 "tensor_attrs": {"is_shuffled": {w: True}}}
        got = CI.probe_shared_gate_up(facts)
        self.assertEqual(got[0], {"shared_gate_up_repacked": True,
                                  "shared_gate_up_scale": "ffn.shared_experts._gateup_scale"})
        for ta in (None, {}, {"is_shuffled": {}}, {"is_shuffled": {w: False}}, {"is_shuffled": {"other": True}}):
            self.assertIsNone(CI.probe_shared_gate_up(dict(facts, tensor_attrs=ta)), ta)

    def test_identity_without_aliases(self):
        self.assertEqual(CI.suffix_alternatives(["a", "b"], None), ["a", "b"])
        self.assertEqual(CI.suffix_alternatives(["a", "b"], {"weight_suffix": {"a": "a2"}}), ["a", "a2", "b"])
        f = {"x": 1}
        self.assertEqual(CI.apply_fact_overrides(f, None), ({"x": 1}, {}, []))
        f, applied, ignored = CI.apply_fact_overrides(
            {"shared_gate_up_repacked": False}, {"facts_override": {"shared_gate_up_repacked": True, "tp": 8}})
        self.assertEqual((f, ignored), ({"shared_gate_up_repacked": True}, ["tp"]))

    def test_role_tensor_reads_the_suffix_alias_only_with_aliases(self):
        facts = {"weight_index": {"ffn.experts.routed_experts|w13_weight_triton.storage.data": [[1], "uint8", [1]]},
                 "all_names": ["ffn.experts.routed_experts|w13_weight_triton.storage.data"]}
        self.assertIsNone(CD.role_tensor(facts, "mlp.experts", ["w13_weight.storage.data"]))
        facts["run_aliases"] = {"weight_suffix": {"w13_weight.storage.data": "w13_weight_triton.storage.data"}}
        self.assertEqual(CD.role_tensor(facts, "mlp.experts", ["w13_weight.storage.data"]),
                         "ffn.experts.routed_experts|w13_weight_triton.storage.data")
        # the table's own name wins when the layer holds it
        facts["weight_index"]["ffn.experts.routed_experts|w13_weight.storage.data"] = [[1], "uint8", [1]]
        facts["all_names"].append("ffn.experts.routed_experts|w13_weight.storage.data")
        self.assertEqual(CD.role_tensor(facts, "mlp.experts", ["w13_weight.storage.data"]),
                         "ffn.experts.routed_experts|w13_weight.storage.data")

    def test_parse_backends_override(self):
        base = CA.parse_backends({}, [], tables_root=CD.TABLES_ROOT)
        self.assertEqual(base, CA.parse_backends({}, [], tables_root=CD.TABLES_ROOT, moe_raw_override=None))
        self.assertNotIn("moe_source", base)
        got = CA.parse_backends({}, [], tables_root=CD.TABLES_ROOT, moe_raw_override="TRITON_UNFUSED")
        self.assertEqual((got["moe_raw"], got["moe_table"], got["moe_source"]),
                         ("TRITON_UNFUSED", "triton_unfused_mxfp4_moe", "run_aliases"))
        # a recorded name that maps to a table wins; an unknown override is ignored
        reg = CA.parse_backends({"moe_backend": "aiter_w4a16_moe"}, [], tables_root=CD.TABLES_ROOT,
                                moe_raw_override="TRITON_UNFUSED")
        self.assertEqual((reg["moe_table"], reg.get("moe_source")), ("aiter_w4a16_moe", None))
        self.assertEqual(CA.parse_backends({}, [], tables_root=CD.TABLES_ROOT, moe_raw_override="NOPE"), base)

    def test_parse_backends_prepare_finalize_override(self):
        base = CA.parse_backends({}, [], tables_root=CD.TABLES_ROOT)
        self.assertEqual(base, CA.parse_backends({}, [], tables_root=CD.TABLES_ROOT, prepare_finalize_override=None))
        got = CA.parse_backends({}, [], tables_root=CD.TABLES_ROOT, moe_raw_override="TRITON_UNFUSED",
                                prepare_finalize_override="MoEPrepareAndFinalizeNoDPEPModular")
        self.assertEqual(got["moe_prepare_finalize"], "MoEPrepareAndFinalizeNoDPEPModular")
        # a logged line always wins over the run-local fact
        logged = CA.parse_backends({}, ["INFO Using MoEPrepareAndFinalizeOther"], tables_root=CD.TABLES_ROOT,
                                   prepare_finalize_override="MoEPrepareAndFinalizeNoDPEPModular")
        self.assertEqual(logged["moe_prepare_finalize"], "MoEPrepareAndFinalizeOther")

    def test_model_load_prepare_finalize(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(CI.model_load_prepare_finalize(d), (None, None))          # no log: nothing
            log = os.path.join(d, "draft_run.err")
            with open(log, "w") as fh:
                fh.write("INFO [base.py:314] Using MoEPrepareAndFinalizeNoDPEPModular\nother\n"
                         "(Worker pid=1) INFO [base.py:314] Using MoEPrepareAndFinalizeNoDPEPModular\n")
            name, ev = CI.model_load_prepare_finalize(d)
            self.assertEqual(name, "MoEPrepareAndFinalizeNoDPEPModular")
            self.assertEqual((ev["file"], ev["lines"]), (log, [1, 3]))
            with open(log, "a") as fh:                                                   # two names: never guessed
                fh.write("INFO Using MoEPrepareAndFinalizeSomethingElse\n")
            name, ev = CI.model_load_prepare_finalize(d)
            self.assertIsNone(name)
            self.assertEqual(len(ev["ambiguous"]), 2)

    def test_moe_emitter_weight_alias(self):
        import contract_ref_emit_moe as EM
        from contract_ref_emit import Gap

        class Ctx:
            specs = {"e": {"ref_weights": {"w13": "mlp.experts|w13_weight.storage.data"}}}
            by_id = {"e": {"weights": ["ffn.experts.routed_experts|w13_weight_triton.storage.data"]}}
            F = {}
        with self.assertRaises(Gap):
            EM._weight(Ctx, "e", "w13")
        Ctx.F = {"run_aliases": {"weight_suffix": {"w13_weight.storage.data": "w13_weight_triton.storage.data"}}}
        self.assertEqual(EM._weight(Ctx, "e", "w13"), "ffn.experts.routed_experts|w13_weight_triton.storage.data")

    def test_native_sources_problems_reads_the_symbol_alias(self):
        d = tempfile.mkdtemp()
        try:
            src = os.path.join(d, "attention.py")
            with open(src, "w") as fh:
                fh.write("def fill_x():\n    pass\n")
            with open(os.path.join(d, "stages.json"), "w") as fh:
                json.dump({"stages": [{"id": "attn"}]}, fh)
            with open(os.path.join(d, "native_sources.json"), "w") as fh:
                json.dump({"attn": [{"file": src, "symbol": "_fill_x", "what": "w"}]}, fh)
            self.assertEqual(len(CS.native_sources_problems(d)[1]), 1)
            with open(os.path.join(d, CI.RUN_ALIASES), "w") as fh:
                json.dump({"schema": CI.SCHEMA, "symbol": {"vllm/other.py": {"_fill_x": "fill_x"}}}, fh)
            self.assertEqual(len(CS.native_sources_problems(d)[1]), 1)     # another file's rename
            with open(os.path.join(d, CI.RUN_ALIASES), "w") as fh:
                json.dump({"schema": CI.SCHEMA, "symbol": {"attention.py": {"_fill_x": "fill_x"}}}, fh)
            self.assertEqual(CS.native_sources_problems(d), ([], []))
            # identified on another task's weight index: not applied (finish passes its task)
            task = os.path.join(d, "task")
            os.makedirs(os.path.join(task, "layer_weights"))
            with open(os.path.join(task, "layer_weights", "rank0.json"), "w") as fh:
                fh.write("{}")
            with open(os.path.join(d, CI.RUN_ALIASES), "w") as fh:
                json.dump({"schema": CI.SCHEMA, "symbol": {"attention.py": {"_fill_x": "fill_x"}},
                           "task_weight_index_sha256": "0" * 64}, fh)
            self.assertEqual(len(CS.native_sources_problems(d, task)[1]), 1)
            with open(os.path.join(d, CI.RUN_ALIASES), "w") as fh:
                json.dump({"schema": CI.SCHEMA, "symbol": {"attention.py": {"_fill_x": "fill_x"}},
                           "task_weight_index_sha256": CI.weight_index_sha(task)}, fh)
            self.assertEqual(CS.native_sources_problems(d, task), ([], []))
        finally:
            shutil.rmtree(d)


# ---------------------------------------------------------------------------------------------------------------
# identify + re-draft
# ---------------------------------------------------------------------------------------------------------------

class IdentifyTest(_Env):
    def test_identify_then_draft_new_image(self):
        task = _task(self.work, "dsv4_new")
        out = os.path.join(self.work, "c")
        self.draft(task, out)
        before = sorted(os.listdir(out))
        rep = CI.identify(task, out, framework_src=self.src)
        self.assertEqual(sorted(set(os.listdir(out)) - set(before)), [CI.IDENTIFY_REPORT, CI.RUN_ALIASES])
        ra = json.load(open(os.path.join(out, CI.RUN_ALIASES)))
        self.assertEqual(ra["schema"], CI.SCHEMA)
        self.assertEqual(ra["moe_raw"], "TRITON_UNFUSED")
        self.assertEqual(ra["weight_suffix"], {"w13_weight.storage.data": "w13_weight_triton.storage.data",
                                               "w2_weight.storage.data": "w2_weight_triton.storage.data"})
        self.assertEqual(list(ra["symbol"].values()),
                         [{"_fill_short_context_topk_indices": "fill_short_context_topk_indices"}])
        self.assertTrue(list(ra["symbol"])[0].endswith("deepseek_v4/attention.py"), ra["symbol"])
        self.assertEqual(rep["model_source"]["path"], self.src)       # $MK_VLLM_SRC (set by _Env) wins
        self.assertEqual(rep["model_source"]["how"], "$MK_VLLM_SRC")
        self.assertIn("shared_gate_up_repacked", rep["facts_override"]["evidence"])
        self.assertEqual(rep["facts_override"]["evidence"]["shared_gate_up_repacked"]["stage"], "shared_gate_up")
        self.assertEqual(ra["facts_override"], {"shared_gate_up_repacked": True,
                                                "shared_gate_up_scale": "ffn.shared_experts._gateup_scale"})
        self.assertEqual(ra["task_weight_index_sha256"], CI.weight_index_sha(task))
        cands = rep["moe"]["candidates"]
        self.assertEqual(cands["triton_unfused_mxfp4_moe"]["verdict"], "eligible")
        self.assertTrue(all(p["found"] for p in cands["triton_unfused_mxfp4_moe"]["capability"]))
        self.assertIn("out of scope", cands["aiter_w4a16_moe"]["verdict"])
        sp = rep["sparse"]["wk_weights_proj assignment"]
        self.assertEqual([h["file"] for h in sp["found"]], ["model_executor/layers/sparse_attn_indexer.py"])
        self.assertFalse(sp["at_expected_file"])
        self.assertTrue(sp["record_only"])
        self.assertEqual(rep["unresolved_after"], [])
        # the re-draft into the same contract dir reads the aliases; what is left are the fake source's missing
        # names (it holds only a few of the cited ones), never the renamed helper, the MoE or the structure flip
        r, err = self.draft(task, out)
        left = json.load(open(os.path.join(out, CI.TABLE_UNRESOLVED)))["entries"]
        self.assertEqual({e["why"] for e in left}, {"symbol"})
        self.assertFalse(any("_fill_short_context_topk_indices" in e["evidence"]["missing"] for e in left))
        router, experts = _stage(out, "router"), _stage(out, "experts_ar")
        self.assertEqual((router["template"]["backend"], router["template"]["resolve_ok"]),
                         ("vllm/triton_unfused_mxfp4_moe", True))
        self.assertEqual(experts["template"]["backend"], "vllm/triton_unfused_mxfp4_moe")
        self.assertEqual(experts["weights"][0], "ffn.experts.routed_experts|w13_weight_triton.storage.data")
        self.assertNotIn("moe_prepare_finalize", ra)       # no draft_run.err in C: the log-only fact stays missing
        self.assertEqual(_stage(out, "shared_gate_up")["template"]["backend"], "vllm/fp8_bpreshuffle_linear")
        dr = json.load(open(os.path.join(out, "draft_report.json")))
        self.assertEqual(dr["backends"]["moe_table"], "triton_unfused_mxfp4_moe")
        self.assertEqual(dr["run_aliases"]["moe_raw"], "TRITON_UNFUSED")
        self.assertEqual(dr["run_aliases"]["facts_override"]["shared_gate_up_repacked"], {"was": False, "now": True})
        ns = json.load(open(os.path.join(out, "native_sources.json")))
        idx = [e for e in ns["attn"] if "symbol_alias" in e]
        self.assertEqual(len(idx), 1)
        self.assertIn("fill_short_context_topk_indices", idx[0]["symbol"])
        self.assertNotIn("_fill_short_context_topk_indices", idx[0]["symbol"])
        # the MoE stages' refs are drafted from the knowledge table (native_fallback) with the renamed tensors
        self.assertIn("router", dr["ref_emit"]["runnable"])
        self.assertIn("experts_ar", dr["ref_emit"]["runnable"])
        self.assertIn("w13_weight_triton.storage.data", open(os.path.join(out, "ref_stages.py")).read())
        # nothing left to report (no native sources read): the earlier draft's table_unresolved.json is removed
        with mock.patch.object(CD, "source_roots", lambda: {}):
            r, err = self.draft(task, out)
        self.assertNotIn("TABLE_UNRESOLVED", err)
        self.assertNotIn("table_unresolved", r)
        self.assertFalse(os.path.exists(os.path.join(out, CI.TABLE_UNRESOLVED)))

    def test_prepare_finalize_from_this_contracts_model_load(self):
        # the draft --check-refs model load of THIS contract logged the prepare / finalize class (INFO on 0.34):
        # identify records it and the re-draft resolves the experts op's log-only fact
        task = _task(self.work, "dsv4_new")
        out = os.path.join(self.work, "c")
        self.draft(task, out)
        with open(os.path.join(out, "draft_run.err"), "w") as fh:
            fh.write("(MainProcess pid=1) INFO 11-26 16:10:58 [base.py:314] Using MoEPrepareAndFinalizeNoDPEPModular\n")
        rep = CI.identify(task, out, framework_src=self.src)
        ra = json.load(open(os.path.join(out, CI.RUN_ALIASES)))
        self.assertEqual(ra["moe_prepare_finalize"], "MoEPrepareAndFinalizeNoDPEPModular")
        self.assertEqual(rep["moe"]["prepare_finalize"]["name"], "MoEPrepareAndFinalizeNoDPEPModular")
        self.draft(task, out)
        dr = json.load(open(os.path.join(out, "draft_report.json")))
        self.assertEqual(dr["backends"].get("moe_prepare_finalize", "MoEPrepareAndFinalizeNoDPEPModular"),
                         "MoEPrepareAndFinalizeNoDPEPModular")
        experts = _stage(out, "experts_ar")
        missing = [n for n in (experts.get("template") or {}).get("resolve_notes", {}).get("missing", [])]
        self.assertFalse(any("prepare_finalize" in str(m) for m in missing), experts.get("template"))

    def test_identify_old_image(self):
        """Old image: the backend is identified without any rename; nothing else maps."""
        task = _task(self.work, "dsv4_old")
        out = os.path.join(self.work, "c")
        old_src = dict(FAKE_SRC_NEW)
        old_src["vllm/models/deepseek_v4/attention.py"] = old_src["vllm/models/deepseek_v4/attention.py"].replace(
            "def fill_short", "def _fill_short")
        shutil.rmtree(self.src)
        _write_tree(self.src, old_src)
        self.draft(task, out)
        CI.identify(task, out, framework_src=self.src)
        ra = json.load(open(os.path.join(out, CI.RUN_ALIASES)))
        self.assertEqual(ra["moe_raw"], "TRITON_UNFUSED")
        for k in ("weight_suffix", "symbol", "facts_override"):
            self.assertNotIn(k, ra)
        self.draft(task, out)
        self.assertEqual(_stage(out, "experts_ar")["weights"][0], "ffn.experts.routed_experts|w13_weight.storage.data")
        self.assertEqual(_stage(out, "router")["template"]["backend"], "vllm/triton_unfused_mxfp4_moe")
        left = json.load(open(os.path.join(out, CI.TABLE_UNRESOLVED)))["entries"]
        self.assertEqual({e["why"] for e in left}, {"symbol"})      # only the fake source's missing names

    def test_no_framework_source_identifies_no_backend(self):
        task = _task(self.work, "dsv4_old")
        out = os.path.join(self.work, "c")
        empty = os.path.join(self.work, "empty")
        os.makedirs(empty)
        self.draft(task, out)
        with mock.patch.object(CD, "source_roots", lambda: {}):
            rep = CI.identify(task, out, framework_src=empty)
        self.assertIsNone(rep["moe"]["picked"])
        self.assertIsNone(rep["run_aliases"])
        self.assertFalse(os.path.exists(os.path.join(out, CI.RUN_ALIASES)))
        self.assertTrue(os.path.exists(os.path.join(out, CI.IDENTIFY_REPORT)))

    def test_aliases_of_another_task_are_not_applied(self):
        task = _task(self.work, "dsv4_new")
        out = os.path.join(self.work, "c")
        os.makedirs(out)
        with open(os.path.join(out, CI.RUN_ALIASES), "w") as fh:
            json.dump({"schema": CI.SCHEMA, "moe_raw": "TRITON_UNFUSED", "task_weight_index_sha256": "0" * 64}, fh)
        r, _ = self.draft(task, out)
        self.assertIsNone(_stage(out, "router")["template"])
        self.assertTrue(any("another weight index" in p for p in r["report"]["problems"]))
        self.assertNotIn("run_aliases", json.load(open(os.path.join(out, "draft_report.json"))))

    def test_identify_refuses_knowledge(self):
        with self.assertRaises(SystemExit):
            CI.guard_path(os.path.join(KNOWLEDGE, "x"))

    def test_structure_override_only_for_a_reported_structure_entry(self):
        """The shared_gate_up probe fires on the new task, but a draft that reported no ``why: structure`` entry
        for it (the selected variant resolved) gets no facts_override: recorded under ``not_applied``."""
        task = _task(self.work, "dsv4_new")
        out = os.path.join(self.work, "c")
        self.assertIsNotNone(CI.probe_shared_gate_up(CD.collect_facts(task)))
        with mock.patch.object(CD, "_template_unresolved", lambda *a, **k: None):
            rep = CI.identify(task, out, framework_src=self.src)
        self.assertEqual(rep["facts_override"]["map"], {})
        self.assertIn("shared_gate_up_repacked", rep["facts_override"]["not_applied"])
        ra = json.load(open(os.path.join(out, CI.RUN_ALIASES)))     # the MoE / symbol mappings still apply
        self.assertNotIn("facts_override", ra)
        self.assertEqual(ra["moe_raw"], "TRITON_UNFUSED")

    def test_a_stale_run_aliases_is_set_aside_when_nothing_maps(self):
        """identify run 1 maps the backend; run 2 (no usable source) finds nothing: run 1's file is renamed
        ``.stale`` (reported), so the next draft no longer applies it."""
        task = _task(self.work, "dsv4_old")
        out = os.path.join(self.work, "c")
        self.draft(task, out)
        CI.identify(task, out, framework_src=self.src)
        ra_path = os.path.join(out, CI.RUN_ALIASES)
        first = open(ra_path).read()
        empty = os.path.join(self.work, "empty")
        os.makedirs(empty)
        with mock.patch.object(CD, "source_roots", lambda: {}):
            rep = CI.identify(task, out, framework_src=empty)
        self.assertIsNone(rep["run_aliases"])
        self.assertFalse(os.path.exists(ra_path))
        self.assertEqual(rep["stale_run_aliases"], ra_path + ".stale")
        self.assertEqual(open(ra_path + ".stale").read(), first)
        self.assertEqual(CI.brief(rep)["stale_run_aliases"], ra_path + ".stale")
        self.assertEqual(json.load(open(os.path.join(out, CI.IDENTIFY_REPORT)))["stale_run_aliases"],
                         ra_path + ".stale")
        r, _ = self.draft(task, out)
        self.assertIsNone(_stage(out, "router")["template"])
        self.assertNotIn("run_aliases", json.load(open(os.path.join(out, "draft_report.json"))))

    def test_framework_src_is_the_model_source_when_unset(self):
        """$MK_VLLM_SRC unset: identify reads the model-source facts from --framework-src for its trials (so aiter
        is ruled out by the model's scoring / routed scaling), records it, and restores the environment."""
        os.environ.pop("MK_VLLM_SRC", None)
        task = _task(self.work, "dsv4_new")
        out = os.path.join(self.work, "c")
        rep = CI.identify(task, out, framework_src=self.src)
        self.assertNotIn("MK_VLLM_SRC", os.environ)
        self.assertEqual((rep["model_source"]["env"], rep["model_source"]["path"]), ("MK_VLLM_SRC", self.src))
        self.assertTrue(rep["model_source"]["how"].startswith("--framework-src"))
        self.assertEqual(rep["problems"], [])
        ra = json.load(open(os.path.join(out, CI.RUN_ALIASES)))
        self.assertEqual((ra["moe_raw"], ra["model_source"]), ("TRITON_UNFUSED", self.src))
        self.assertEqual(CI.brief(rep)["model_source"], {"env": "MK_VLLM_SRC", "path": self.src})
        # a set variable naming another tree wins and is a report problem
        other = os.path.join(self.work, "other")
        os.makedirs(other)
        with mock.patch.dict(os.environ, {"MK_VLLM_SRC": other}):
            rep2 = CI.identify(task, out, framework_src=self.src)
            self.assertEqual(os.environ["MK_VLLM_SRC"], other)
        self.assertEqual(rep2["model_source"]["path"], other)
        self.assertTrue(any("is not the --framework-src root" in p for p in rep2["problems"]), rep2["problems"])

    def test_sglang_model_source_is_read_at_call_time(self):
        """collect_facts reads $MK_SGLANG_SRC when it is called (identify sets it for its trials); unset = the
        import-time default as before."""
        seen = []

        class _Stop(Exception):
            pass

        def read(_tc, src, _cfg):
            seen.append(src)
            raise _Stop
        task = _task(self.work, "dsv4_old")
        os.environ.pop("MK_SGLANG_SRC", None)
        with mock.patch.object(CD.MS, "read", read):
            for env in (None, "/x/python"):
                if env:
                    os.environ["MK_SGLANG_SRC"] = env
                with self.assertRaises(_Stop):
                    CD.collect_facts(task, framework="sglang")
        self.assertEqual(seen, [CD.BT.src_for("sglang"), "/x/python"])


class KnowledgeUntouchedTest(unittest.TestCase):
    """draft -> identify -> draft (and fit-params on a contract holding run_aliases.json) through the CLI in
    subprocesses WITHOUT PYTHONDONTWRITEBYTECODE: every file under knowledge/ (and the set of paths) is unchanged,
    identify wrote only its two files; the bytecode the subprocesses leave outside knowledge/ is removed."""

    def test_knowledge_hashes_unchanged(self):
        work = tempfile.mkdtemp(prefix="w2kn_")
        try:
            stack = contextlib.ExitStack()
            stack.enter_context(no_new_pycache())
            self.addCleanup(stack.close)
            src = os.path.join(work, "fwsrc")
            _write_tree(src, FAKE_SRC_NEW)
            task = _task(work, "dsv4_new")
            out = os.path.join(work, "c")
            env = {k: v for k, v in os.environ.items() if k not in ("PYTHONDONTWRITEBYTECODE", CD.IMAGE_DIGEST_ENV)}
            env.update(MK_VLLM_SRC=src, HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
            before = kn_hashes()
            cs = os.path.join(SCRIPTS, "contract_stage.py")
            run = lambda *a: subprocess.run([sys.executable, cs, *a], env=env, capture_output=True, text=True,
                                            timeout=900)
            p1 = run("draft", "--task", task, "--out", out, "--json-only")
            self.assertIn('"table_unresolved"', p1.stdout, p1.stderr[-2000:])
            listed = sorted(os.listdir(out))
            p2 = run("identify", "--task", task, "--contract", out, "--framework-src", src)
            self.assertIn("CONTRACT_IDENTIFY: ALIASES", p2.stderr, p2.stdout + p2.stderr[-2000:])
            self.assertEqual(json.loads(p2.stdout)["moe_raw"], "TRITON_UNFUSED")
            self.assertEqual(sorted(set(os.listdir(out)) - set(listed)), [CI.IDENTIFY_REPORT, CI.RUN_ALIASES])
            p3 = run("draft", "--task", task, "--out", out, "--json-only")
            self.assertNotIn('"table_unresolved"', p3.stdout, p3.stderr[-2000:])
            self.assertEqual(kn_hashes(), before)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_fit_params_with_run_aliases_leaves_knowledge_alone(self):
        """fit-params (the CPU torch fixture of test_fit_params) on a contract that holds C/run_aliases.json:
        PASS, knowledge/ unchanged, the run aliases byte-identical (fit-params' work copies carry them)."""
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch")
        sys.path.insert(0, _HERE)
        import test_fit_params as TF
        root = tempfile.mkdtemp(prefix="w2fp_")
        try:
            with no_new_pycache():
                task, c = TF.make_fixture(root)
                TF.write_refs(c)
                ra_path = os.path.join(c, CI.RUN_ALIASES)
                with open(ra_path, "w") as fh:
                    json.dump({"schema": CI.SCHEMA, "task": task, "task_weight_index_sha256": CI.weight_index_sha(task),
                               "facts_override": {"shared_gate_up_repacked": True}}, fh)
                ra_bytes = open(ra_path, "rb").read()
                before = kn_hashes()
                env = {k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"}
                env.update(HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
                p = subprocess.run([sys.executable, os.path.join(SCRIPTS, "contract_stage.py"), "fit-params",
                                    "--task", task, "--contract", c, "--all"], env=env, capture_output=True,
                                   text=True, timeout=600)
                self.assertIn("CONTRACT_FIT: PASS", p.stdout, p.stdout + p.stderr[-2000:])
                self.assertEqual(kn_hashes(), before)
                self.assertEqual(open(ra_path, "rb").read(), ra_bytes)
        finally:
            shutil.rmtree(root, ignore_errors=True)


class DraftByteIdentityTest(unittest.TestCase):
    """Without C/run_aliases.json the six draft files are byte-identical to the pre-W2 tree's (golden sha256 from
    tests/_w2_draft_sha.py run against robust2 edaa70f0); W2 adds only table_unresolved.json."""

    def test_six_files_match_the_pre_w2_golden(self):
        gold = json.load(open(os.path.join(FIX, "golden_sha256.json")))
        for name in ("dsv4_old", "dsv4_new"):
            work = tempfile.mkdtemp(prefix="w2id_")
            try:
                env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
                p = subprocess.run([sys.executable, os.path.join(_HERE, "_w2_draft_sha.py"), SCRIPTS,
                                    os.path.join(FIX, name), os.path.join(FIX, "model"), work],
                                   env=env, capture_output=True, text=True, timeout=900)
                self.assertEqual(p.returncode, 0, p.stderr[-2000:])
                got = json.loads(p.stdout)
                want = gold[name].get(got["env"])
                if want is None:
                    self.skipTest(f"no golden for env {got['env']}")
                self.assertEqual({f: got["files"].get(f) for f in SIX}, want, name)
                self.assertEqual(sorted(set(got["files"]) - set(SIX)), [CI.TABLE_UNRESOLVED], name)
            finally:
                shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
