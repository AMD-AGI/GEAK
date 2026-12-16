"""CPU tests of requalify.py (fw_port D): precheck (framework stamp, KV layout, weight paths + rename candidates, bind,
probe), contract-copy and seed.

Task dirs are synthetic; layer_weights / kv.json / sglang_capture.json come from minimal extracts of the real R1 data
(tests/fixtures/requalify: DSv4 csa_moe vLLM 0.32 -> 0.34, MiMo full_moe SGLang 20261115 -> 20261126).
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
_FIX = os.path.join(_HERE, "fixtures", "requalify")
sys.path.insert(0, _SCRIPTS)

import requalify as RQ  # noqa: E402

OLD_FW = {"name": "vllm", "version": "0.32.1rc1.dev602+g5d35ce393.rocm100", "commit": "5d35ce393",
          "src_commit": "f09d5e30", "image_digest": "sha256:0c03"}
NEW_FW = {"name": "vllm", "version": "0.34.1rc1.dev173+g5aea30579.rocm100", "commit": "5aea30579",
          "src_commit": "5aea3057", "image_digest": "sha256:52b7",
          "packages": {"torch": {"dist": "torch", "version": "2.13.0", "commit": ""}}}
BIND = {"kind": "rebind", "target": "vllm.models.deepseek_v4.amd.model:DeepseekV4DecoderLayer",
        "impl_module": "mk_adapter", "impl_attr": "MkDeepseekV4DecoderLayer", "file": "kernel_src/mk_adapter.py"}
KERNEL_STAGE = '''"""stage_experts_ar (old kernel, R1 shape)."""
W13_PATH = 'ffn.experts.routed_experts|w13_weight.storage.data'# w13 data's attribute path
W2_PATH = 'ffn.experts.routed_experts|w2_weight.storage.data'# w2 data's attribute path
GATE_PATH = 'ffn.gate.weight'
SCALE_PATH = 'attn._wo_b_scale'
NOT_A_PATH = 'torch.bfloat16'
'''
ADAPTER = '''from mk_runtime import guard


class MkDeepseekV4DecoderLayer:
    def forward(self, *a):
        guard.admit(self, "ks")
'''


KV_DOC = {"cache": "contract", "kv_strides": {"page": 192, "head": 192, "pos": 0, "v_offset": 0},
          "v_strides": {"page": 128, "head": 128, "pos": 0}, "block_size": 1, "kv_fmt": "fp8_e4m3fnuz"}


def _fx(name):
    with open(os.path.join(_FIX, name)) as fh:
        return json.load(fh)


def _write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        if isinstance(obj, str):
            fh.write(obj)
        else:
            json.dump(obj, fh)
    return path


def make_task(root, name, fw, rank0, kv=None, sgl=None, bind=BIND, kind="csa_moe", layer_class=None):
    t = os.path.join(root, "eval_" + name, "layers", f"{name}_task")
    meta = {"layer_kind": kind, "tp": 4, "framework": fw, "candidate_bind": bind,
            "target_callable": bind["target"] + ".forward"}
    _write(os.path.join(t, "meta.json"), meta)
    r0 = dict(rank0)
    if layer_class:
        r0["layer_class"] = layer_class
    _write(os.path.join(t, "layer_weights", "rank0.json"), r0)
    if kv is not None:
        _write(os.path.join(t, "facts", "kv.json"), kv)
    if sgl is not None:
        _write(os.path.join(t, "facts", "sglang_capture.json"), sgl)
    _write(os.path.join(t, "kernel_src", "mk_adapter.py"), "# task stub adapter\n")
    _write(os.path.join(t, "kernel_src", "mk_runtime", "__init__.py"), "# runtime\n")
    return t


def make_kernel(root, stage=KERNEL_STAGE):
    ks = os.path.join(root, "old_kernel_src")
    _write(os.path.join(ks, "stage_experts_ar.py"), stage)
    _write(os.path.join(ks, "mk_adapter.py"), ADAPTER)
    _write(os.path.join(ks, "mk_csa_moe.py"), "# fused kernel\n")
    _write(os.path.join(ks, "mk_kv_layout.json"), dict(KV_DOC, contract="/old/contracts/csa_moe"))
    _write(os.path.join(ks, "mk_runtime", "__init__.py"), "# OLD runtime\n")
    _write(os.path.join(ks, "mk_runtime", "names.py"), "X = 'ffn.gate.weight'\n")    # mk_runtime is not scanned
    return ks


def make_contract(root, weights=(), attn=None, name="contract"):
    c = os.path.join(root, name)
    stages = [{"id": "experts_ar", "weights": list(weights)}]
    if attn:
        stages.append(attn)
    _write(os.path.join(c, "stages.json"), {"layer_kind": "csa_moe", "stages": stages})
    for f in ("ref_stages.py", "refusals.json"):
        _write(os.path.join(c, f), "# x\n" if f.endswith(".py") else [])
    for f in RQ.OLD_VERDICTS:
        _write(os.path.join(c, f), {"ok": True, "old": True})
    return c


SGL_ATTN = {"id": "attn", "weights": [],
            "template": {"op": "decode_attention",
                         "deploy": {"kv_cache_stride": [192, 192, 1], "v_cache_stride": [128, 128, 1],
                                    "block_table_stride": 140004},
                         "op_params": {"bt_rows": "req_pool", "bt_stride": 140004}},
            "kv_write": {"layout": {"kv_strides": {"page": 192, "head": 192, "pos": 0, "v_offset": 0},
                                    "v_strides": {"page": 128, "head": 128, "pos": 0}, "kv_fmt": "fp8_e4m3fnuz",
                                    "kv_heads": 1, "qk": 192, "v": 128, "block_size": 1}}}


class _Tmp(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="rq_test_")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)


class TestPrecheckDsv4(_Tmp):
    """The R1 vLLM case: w13_weight / w2_weight -> *_triton, framework 0.32 -> 0.34."""

    def setUp(self):
        super().setUp()
        kv = _fx("dsv4_kv.json")
        self.old = make_task(self.root, "old", OLD_FW, _fx("dsv4_old_rank0.json"), kv=kv)
        self.new = make_task(self.root, "new", NEW_FW, _fx("dsv4_new_rank0.json"), kv=kv)
        self.ks = make_kernel(self.root)
        self.c = make_contract(self.root, weights=[
            "ffn.experts.routed_experts|w13_weight.storage.data",
            "ffn.experts.routed_experts|quant_method.moe_quant_config._w1.scale.b_mx_scale.storage.data",
            "ffn.experts.routed_experts|w2_weight.storage.data", "attn.wo_b.weight_scale_inv"])

    def test_weight_rename_found(self):
        r = RQ.precheck(self.ks, self.old, self.new, self.c)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["schema"], "mk.requalify_precheck/1")
        w = r["weights"]
        self.assertEqual(sorted(w["missing"]), ["ffn.experts.routed_experts|w13_weight.storage.data",
                                                "ffn.experts.routed_experts|w2_weight.storage.data"])
        self.assertEqual(w["renames"]["ffn.experts.routed_experts|w13_weight.storage.data"][0],
                         "ffn.experts.routed_experts|w13_weight_triton.storage.data")
        self.assertEqual(w["renames"]["ffn.experts.routed_experts|w2_weight.storage.data"][0],
                         "ffn.experts.routed_experts|w2_weight_triton.storage.data")
        # the plain parameter of the same owner + spec is a (lower ranked) candidate too
        self.assertIn("ffn.experts.routed_experts.w13_weight",
                      w["renames"]["ffn.experts.routed_experts|w13_weight.storage.data"])
        det = w["rename_details"]["ffn.experts.routed_experts|w13_weight.storage.data"]["candidates"][0]
        self.assertTrue(det["same_form"] and det["spec_match"])
        # where the paths are read: the kernel literal (file:line) and the Contract
        where = w["read"]["ffn.experts.routed_experts|w13_weight.storage.data"]["where"]
        self.assertIn("stage_experts_ar.py:2", where)
        self.assertIn("stages.json experts_ar.weights", where)
        # present: a param, an attr that moved sections, an old alias that is a param now
        for p in ("ffn.gate.weight", "attn._wo_b_scale", "attn.wo_b.weight_scale_inv"):
            self.assertTrue(w["read"][p]["present"], p)
        self.assertNotIn("torch.bfloat16", w["read"])
        self.assertEqual(r["verdict"], "repair_needed")
        self.assertTrue(any("w13_weight_triton" in x for x in r["reasons"]))

    def test_framework_diff(self):
        r = RQ.precheck(self.ks, self.old, self.new, self.c)
        fw = r["framework"]
        self.assertFalse(fw["same"])
        keys = {d["key"]: d for d in fw["diffs"]}
        self.assertEqual(keys["version"]["new"], NEW_FW["version"])
        self.assertIn("commit", keys)
        self.assertIn("image_digest", keys)
        self.assertIn("packages.torch", keys)
        self.assertNotIn("name", keys)
        self.assertTrue(r["layout"]["same"], r["layout"])
        self.assertTrue(r["bind"]["same"])

    def test_only_stamp_moved_is_requalify(self):
        new = make_task(self.root, "new2", NEW_FW, _fx("dsv4_old_rank0.json"), kv=_fx("dsv4_kv.json"))
        r = RQ.precheck(self.ks, self.old, new, self.c)
        self.assertEqual(r["verdict"], "requalify", r["reasons"])
        self.assertEqual(r["weights"]["missing"], [])

    def test_refuse_on_bind_or_framework_name(self):
        other = dict(BIND, target="vllm.models.x:OtherLayer")
        new = make_task(self.root, "new3", NEW_FW, _fx("dsv4_new_rank0.json"), kv=_fx("dsv4_kv.json"), bind=other)
        r = RQ.precheck(self.ks, self.old, new, self.c)
        self.assertEqual(r["verdict"], "refuse")
        self.assertFalse(r["bind"]["same"])
        sgl = make_task(self.root, "new4", dict(NEW_FW, name="sglang"), _fx("dsv4_new_rank0.json"))
        self.assertEqual(RQ.precheck(self.ks, self.old, sgl, self.c)["verdict"], "refuse")

    def test_old_weight_index_missing_is_not_requalify(self):
        os.remove(os.path.join(self.old, "layer_weights", "rank0.json"))
        r = RQ.precheck(self.ks, self.old, self.new, make_contract(self.root, name="c2"))
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["weights"]["missing"], [])
        self.assertEqual(r["verdict"], "repair_needed")
        self.assertTrue(any(x.startswith("weight paths not checked") and "rank0.json missing" in x
                            for x in r["reasons"]), r["reasons"])

    def test_bind_target_present_in_old_kernel(self):
        r = RQ.precheck(self.ks, self.old, self.new, self.c)
        ad = r["bind"]["adapter"]
        self.assertTrue(ad["exists"] and ad["defines"] and ad["problem"] is None, ad)
        # renamed adapter class: repair_needed with the reason
        _write(os.path.join(self.ks, "mk_adapter.py"), ADAPTER.replace("MkDeepseekV4DecoderLayer", "Renamed"))
        r = RQ.precheck(self.ks, self.old, self.new, self.c)
        self.assertFalse(r["bind"]["adapter"]["defines"])
        self.assertEqual(r["verdict"], "repair_needed")
        self.assertTrue(any("bind target" in x and "MkDeepseekV4DecoderLayer" in x for x in r["reasons"]))
        # no adapter file at all
        os.remove(os.path.join(self.ks, "mk_adapter.py"))
        r = RQ.precheck(self.ks, self.old, self.new, self.c)
        self.assertFalse(r["bind"]["adapter"]["exists"])
        self.assertTrue(any("bind target" in x and "has no mk_adapter.py" in x for x in r["reasons"]))

    def test_probe_block_refuses(self):
        _write(os.path.join(self.new, "probe", "probe.json"),
               {"schema": "mk.probe/1", "level": "static", "verdict": {"status": "block", "missing": ["vllm.x:y"]}})
        r = RQ.precheck(self.ks, self.old, self.new, self.c)
        self.assertEqual(r["probe"]["status"], "block")
        self.assertEqual(r["verdict"], "refuse")

    def test_missing_inputs_ok_false_never_raises(self):
        r = RQ.precheck(os.path.join(self.root, "nope"), self.old, self.new, os.path.join(self.root, "noc"))
        self.assertFalse(r["ok"])
        self.assertEqual(r["verdict"], "refuse")
        self.assertTrue(any("not a directory" in p for p in r["problems"]))
        self.assertTrue(any("stages.json missing" in p for p in r["problems"]))

    def test_kv_layout_change_found(self):
        kv2 = _fx("dsv4_kv.json")
        kv2["caches"][0]["page_shape"] = [64, 656]
        new = make_task(self.root, "new5", NEW_FW, _fx("dsv4_new_rank0.json"), kv=kv2)
        r = RQ.precheck(self.ks, self.old, new, None)
        self.assertFalse(r["layout"]["same"])
        fields = {(d["tensor"], d["field"]) for d in r["layout"]["diffs"]}
        self.assertIn(("attn", "tail_shape"), fields)
        self.assertIn(("attn", "min_stride0"), fields)
        self.assertTrue(any("no old Contract" in n for n in r["layout"]["notes"]))

    def test_facts_fallback_without_fuse_gate(self):
        kv2 = _fx("dsv4_kv.json")
        kv2["caches"][1]["block_size"] = 128
        new = make_task(self.root, "new6", NEW_FW, _fx("dsv4_new_rank0.json"), kv=kv2)
        orig = RQ._fuse_gate
        RQ._fuse_gate = lambda: None
        try:
            lay = RQ.layout_diff(self.old, new, self.c)
        finally:
            RQ._fuse_gate = orig
        self.assertEqual(lay["method"], "facts_kv")
        self.assertTrue(any("facts/kv.json structural comparison" in n for n in lay["notes"]))
        self.assertIn(("attn.indexer.k_cache", "block_size"), {(d["tensor"], d["field"]) for d in lay["diffs"]})

    def test_cli_writes_out(self):
        out = os.path.join(self.root, "pc", "precheck.json")
        p = subprocess.run([sys.executable, os.path.join(_SCRIPTS, "requalify.py"), "precheck", "--old-kernel-src",
                            self.ks, "--old-task", self.old, "--new-task", self.new, "--old-contract", self.c,
                            "--out", out], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        printed = json.loads(p.stdout)
        self.assertEqual(printed["verdict"], "repair_needed")
        with open(out) as fh:
            self.assertEqual(json.load(fh)["weights"]["missing"], printed["weights"]["missing"])


class TestPrecheckSglang(_Tmp):
    """The R1 SGLang case: req_to_token row stride 140004 -> 140001 (the old Contract bakes 140004)."""

    def test_req_to_token_stride(self):
        r0 = {"params": {"mlp.gate.weight": [[256, 4096], "bfloat16", [4096, 1]]}, "buffers": {}, "attrs": {},
              "deep": {}, "aliases": {}, "tensor_attrs": {}, "layer_class": "sglang.srt.models.mimo_v2:MiMoV2DecoderLayer"}
        fw_o = {"name": "sglang", "version": "0.5.23.dev20261115+gd33d81fa9a"}
        fw_n = {"name": "sglang", "version": "0.5.23.dev20261126+g512127045d"}
        old = make_task(self.root, "o", fw_o, r0, sgl=_fx("sgl_capture_old.json"), kind="full_moe")
        new = make_task(self.root, "n", fw_n, r0, sgl=_fx("sgl_capture_new.json"), kind="full_moe")
        ks = make_kernel(self.root, stage="GATE_PATH = 'mlp.gate.weight'\n")
        c = make_contract(self.root, weights=["mlp.gate.weight"], attn=SGL_ATTN)
        r = RQ.precheck(ks, old, new, c)
        self.assertTrue(r["ok"], r)
        lay = r["layout"]
        self.assertFalse(lay["same"])
        self.assertEqual(lay["extra"]["req_to_token_stride"], {"old": 140004, "new": 140001})
        self.assertEqual(lay["extra"]["contract_block_table_stride"], 140004)
        srcs = {d["source"]: (d["old"], d["new"]) for d in lay["diffs"]}
        self.assertEqual(srcs["facts/sglang_capture.json extra.req_to_token_stride"], (140004, 140001))
        self.assertEqual(srcs["old Contract template.deploy.block_table_stride vs the new engine"], (140004, 140001))
        self.assertEqual(r["weights"]["missing"], [])
        self.assertEqual(r["verdict"], "repair_needed")


class TestContractCopy(_Tmp):
    def test_copy_moves_old_verdicts_and_keeps_existing(self):
        c = make_contract(self.root, weights=["a.b"])
        dst = os.path.join(self.root, "eval", "contracts", "csa_moe")
        r = RQ.contract_copy(c, dst)
        self.assertTrue(r["ok"] and r["copied"], r)
        self.assertTrue(os.path.isfile(os.path.join(dst, "stages.json")))
        for f in RQ.OLD_VERDICTS:
            self.assertFalse(os.path.exists(os.path.join(dst, f)), f)
            self.assertTrue(os.path.isfile(os.path.join(dst, "requalify_old", f)), f)
            self.assertTrue(os.path.isfile(os.path.join(c, f)), "the old Contract is never changed")
        r2 = RQ.contract_copy(c, dst)
        self.assertTrue(r2["ok"] and not r2["copied"] and r2["kept"] and "exists" in r2["skipped"])

    def test_refuses_overlap_before_kept_check(self):
        c = make_contract(self.root, weights=["a.b"])
        for dst in (c, os.path.join(c, "sub"), self.root):
            r = RQ.contract_copy(c, dst)
            self.assertFalse(r["ok"], dst)
            self.assertTrue(any("overlap" in p for p in r["problems"]), r)
        for f in RQ.OLD_VERDICTS:
            self.assertTrue(os.path.isfile(os.path.join(c, f)), "the old Contract is never changed")

    def test_refuses_kept_contract_with_other_stage_ids(self):
        c = make_contract(self.root, weights=["a.b"])
        other = make_contract(self.root, name="other", attn={"id": "attn", "weights": []})
        r = RQ.contract_copy(c, other)
        self.assertFalse(r["ok"])
        self.assertFalse(r["kept"])
        self.assertTrue(any("stage ids" in p and "fresh_contract" in p for p in r["problems"]), r)

    def test_refuses_non_contract(self):
        r = RQ.contract_copy(os.path.join(self.root, "nope"), os.path.join(self.root, "d"))
        self.assertFalse(r["ok"])


def _git(ws, *a):
    return subprocess.run(["git", "-C", ws, "-c", "user.name=t", "-c", "user.email=t@localhost", *a],
                          capture_output=True, text=True, check=True).stdout.strip()


class TestSeed(_Tmp):
    def _prepared(self, kv=None):
        """A stand-in for ``fuse_gate prepare --direct`` of the new task: <out>/workspace (git) + <out>/prepare.json."""
        new = make_task(self.root, "new", NEW_FW, _fx("dsv4_new_rank0.json"), kv=_fx("dsv4_kv.json"))
        out = os.path.join(self.root, "eval_new", "direct", "csa_moe")
        ws = os.path.join(out, "workspace")
        ks = os.path.join(ws, "kernel_src")
        _write(os.path.join(ws, "meta.json"), {"x": 1})
        _write(os.path.join(ks, "mk_adapter.py"), "# task stub adapter\n")
        _write(os.path.join(ks, "mk_guard.json"), {"schema": "mk.guard/1", "framework": {"name": "vllm",
                                                                                          "version": NEW_FW["version"]},
                                                   "tensors": {}})
        _write(os.path.join(ks, "mk_runtime", "__init__.py"), "# NEW runtime\n")
        _write(os.path.join(ks, "mk_runtime", "guard.py"), "# guard\n")
        _write(os.path.join(ks, "mk_kv_layout.json"), dict(kv or KV_DOC, contract="/new/contracts/csa_moe"))
        _write(os.path.join(ks, "stage_attn.py"), "# template fill the old kernel does not have\n")
        subprocess.run(["git", "-C", ws, "init", "-q"], check=True)
        _git(ws, "add", "-A")
        _git(ws, "commit", "-q", "-m", "layer task")
        _write(os.path.join(out, "prepare.json"), {"ok": True, "direct": True, "workspace": ws, "task_dir": new,
                                                   "commit": _git(ws, "rev-parse", "HEAD")})
        return new, ws

    def test_overlay_keeps_guard_and_runtime_and_commits(self):
        new, ws = self._prepared()
        old = make_kernel(self.root)
        before = RQ._fuse_gate().tree_sha(old)
        r = RQ.seed(new, old, ws)
        self.assertTrue(r["ok"], r)
        ks = os.path.join(ws, "kernel_src")
        self.assertEqual(r["kept"], ["mk_guard.json", "mk_kv_layout.json", "mk_runtime"])
        self.assertEqual(sorted(r["overlaid"]), ["mk_adapter.py", "mk_csa_moe.py", "stage_experts_ar.py"])
        # prepare's mk_kv_layout.json (the one mk_guard.json's kv_layout_record matches) is kept; same layout here
        with open(os.path.join(ks, "mk_kv_layout.json")) as fh:
            self.assertEqual(json.load(fh)["contract"], "/new/contracts/csa_moe")
        self.assertEqual(r["kv_layout"], {"old_present": True, "same": True, "diffs": []})
        self.assertEqual(r["warnings"], [])
        self.assertEqual(r["removed"], ["stage_attn.py"])
        with open(os.path.join(ks, "mk_runtime", "__init__.py")) as fh:
            self.assertEqual(fh.read(), "# NEW runtime\n")
        self.assertFalse(os.path.exists(os.path.join(ks, "mk_runtime", "names.py")))
        with open(os.path.join(ks, "mk_guard.json")) as fh:
            self.assertEqual(json.load(fh)["framework"]["version"], NEW_FW["version"])
        with open(os.path.join(ks, "mk_adapter.py")) as fh:
            self.assertEqual(fh.read(), ADAPTER)
        self.assertEqual(r["old_tree_sha"], before)
        self.assertEqual(RQ._fuse_gate().tree_sha(old), before, "the old kernel_src is never written")
        self.assertEqual(_git(ws, "rev-parse", "HEAD"), r["seed_commit"])
        self.assertEqual(_git(ws, "log", "-1", "--format=%s"), f"requalify seed from {before}")
        self.assertEqual(_git(ws, "status", "--porcelain"), "")
        self.assertEqual(r["guard"]["adapter_calls"], [6])
        # a second seed refuses (the workspace moved since prepare) unless --force
        r2 = RQ.seed(new, old, ws)
        self.assertFalse(r2["ok"])
        self.assertTrue(any("--force" in p for p in r2["problems"]))
        r3 = RQ.seed(new, old, ws, force=True)
        self.assertTrue(r3["ok"], r3)

    def test_kv_layout_moved_keeps_prepare_file_and_warns(self):
        moved = json.loads(json.dumps(KV_DOC))
        moved["kv_strides"]["page"] = 256
        moved["kv_fmt"] = "bf16"
        new, ws = self._prepared(kv=moved)
        r = RQ.seed(new, make_kernel(self.root), ws)
        self.assertTrue(r["ok"], r)
        with open(os.path.join(ws, "kernel_src", "mk_kv_layout.json")) as fh:
            doc = json.load(fh)
        self.assertEqual((doc["kv_strides"]["page"], doc["kv_fmt"]), (256, "bf16"))
        self.assertFalse(r["kv_layout"]["same"])
        self.assertEqual({d["key"]: (d["old"], d["new"]) for d in r["kv_layout"]["diffs"]},
                         {"kv_strides.page": (192, 256), "kv_fmt": ("fp8_e4m3fnuz", "bf16")})
        self.assertTrue(any(w.startswith("kv_layout:") and "kv_strides.page 192 -> 256" in w for w in r["warnings"]))

    def test_old_kernel_without_kv_layout_file(self):
        new, ws = self._prepared()
        old = make_kernel(self.root)
        os.remove(os.path.join(old, "mk_kv_layout.json"))
        r = RQ.seed(new, old, ws)
        self.assertTrue(r["ok"], r)
        self.assertTrue(os.path.isfile(os.path.join(ws, "kernel_src", "mk_kv_layout.json")))
        self.assertFalse(r["kv_layout"]["old_present"])
        self.assertTrue(any("before R5" in w for w in r["warnings"]))

    def test_missing_workspace_prints_prepare(self):
        new = make_task(self.root, "new", NEW_FW, _fx("dsv4_new_rank0.json"))
        ws = os.path.join(self.root, "eval_new", "direct", "csa_moe", "workspace")
        r = RQ.seed(new, make_kernel(self.root), ws)
        self.assertFalse(r["ok"])
        self.assertIn("fuse_gate.py prepare --task", r["prepare_command"])
        self.assertIn("--direct --contract", r["prepare_command"])
        self.assertIn(os.path.join("eval_new", "contracts", "csa_moe"), r["prepare_command"])
        self.assertFalse(os.path.exists(ws))

    def test_not_a_prepare_workspace(self):
        new = make_task(self.root, "new", NEW_FW, _fx("dsv4_new_rank0.json"))
        ws = os.path.join(self.root, "somewhere", "workspace")
        os.makedirs(ws)
        r = RQ.seed(new, make_kernel(self.root), ws)
        self.assertFalse(r["ok"])
        self.assertTrue(any("not a fuse_gate prepare --direct workspace" in p for p in r["problems"]))

    def test_cli_seed(self):
        new, ws = self._prepared()
        old = make_kernel(self.root)
        p = subprocess.run([sys.executable, os.path.join(_SCRIPTS, "requalify.py"), "seed", "--new-task", new,
                            "--old-kernel-src", old, "--workspace", ws], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertTrue(json.loads(p.stdout)["seed_commit"])



# ---------------------------------------------------------------------------
# W6: classify (framework numerics vs structural failures) + the numerics evidence
# ---------------------------------------------------------------------------
# minimal extracts of the fw_port D-R1 gates (runs/d_r1/eval/direct/csa_moe/gate.json, self_gate.json)
GATE_SEED_R1 = {"ok": False, "category": "compile", "no_verdict": False,
                "first_failure": {"stage": None, "blocks": "1", "rank": 0, "category": "compile"},
                "feedback": ["category: compile", "evidence: probe: compile: rank 0 (blocks 1) failed: single step 0: "
                             "RuntimeError: the layer has no ffn.experts.routed_experts|w13_weight.storage.data; point "
                             "the w13 path (op_spec.weights) at it"],
                "problems": ["probe: compile: rank 0 (blocks 1) failed"], "guard": {"runtime": []}}
GATE_FIX1_R1 = {"ok": False, "category": "handoff_race", "no_verdict": False, "first_failure": None,
                "feedback": ["category: handoff_race", "evidence: l1: the layer kernel is not correct (FAIL; log l1.log)",
                             "evidence: the probe build passes every stage, single and multi-step, under every block "
                             "count: the error appears only in the installed build (suspected race)"],
                "problems": ["l1: the layer kernel is not correct (FAIL; log l1.log)"],
                "guard": {"runtime": [{"leg": "l1", "rank": r, "admitted": True} for r in range(4)]}}


class TestClassify(_Tmp):
    def _gate(self, doc, name="gate.json"):
        p = os.path.join(self.root, name)
        _write(p, doc)
        return p

    def _evidence(self, **over):
        cap = os.path.join(self.root, "native_kv.pt")
        _write(cap, "x")
        doc = {"schema": RQ.NUMERICS_SCHEMA, "failing_check": "kv_write swa_cache[96]:fresh97",
               "native_source": [{"file": "aiter/ops/triton/mhc.py", "lines": "100-140", "what": "split-K order"}],
               "captured": {"path": cap, "what": "native swa_cache rows, 4 ranks"},
               "hypotheses": [{"name": "old_order", "role": "old_kernel", "bit_exact": 43, "total": 64},
                              {"name": "splitk_4", "role": "candidate", "bit_exact": 64, "total": 64}],
               "verdict": "matched", "chosen": "splitk_4",
               "kernel_change": {"commit": "abc1234", "files": ["kernel_src/stage_hc_attn.py"]}}
        doc.update(over)
        for k in [k for k, v in over.items() if v is None]:
            del doc[k]
        p = os.path.join(self.root, "round1.json")
        _write(p, doc)
        return p

    def test_d_r1_seed_gate_is_weights_even_with_a_numerics_claim(self):
        r = RQ.classify(self._gate(GATE_SEED_R1), None, "numerics")
        self.assertEqual((r["gate_class"], r["failure_class"], r["recommendation"]), ("weights", "weights", None))
        self.assertTrue(any("comes first" in x for x in r["reasons"]), r["reasons"])

    def test_d_r1_value_mismatch(self):
        g = self._gate(GATE_FIX1_R1)
        self.assertEqual(RQ.classify(g)["failure_class"], "numerics_suspect")
        self.assertIsNone(RQ.classify(g)["recommendation"])
        un = RQ.classify(g, os.path.join(self.root, "missing.json"), "numerics")
        self.assertEqual(un["failure_class"], "numerics_unproven")
        self.assertIsNone(un["recommendation"])
        self.assertFalse(un["evidence"]["present"])
        ok = RQ.classify(g, self._evidence(), "numerics")
        self.assertEqual(ok["failure_class"], "numerics", ok)
        self.assertEqual(ok["recommendation"], RQ.RECOMMEND_REGENERATE)
        self.assertEqual(RQ.RECOMMEND_REGENERATE, "regenerate from scratch")
        self.assertTrue(ok["evidence"]["ok"])
        self.assertEqual(ok["evidence"]["best"], "splitk_4")
        # another class named by the turn on a value mismatch is kept (not numerics)
        for ac in ("harness", "kernel", "layout"):
            self.assertEqual(RQ.classify(g, self._evidence(), ac)["failure_class"], ac)
        self.assertEqual(RQ.classify(g, None, "bogus")["failure_class"], "other")

    def test_valid_evidence_without_agent_class_is_the_claim(self):
        # review: a fused:true turn (own gate passed, failure_class empty) wrote valid evidence, the workflow gate fails
        g = self._gate(GATE_FIX1_R1)
        r = RQ.classify(g, self._evidence(), None)
        self.assertEqual((r["failure_class"], r["recommendation"]), ("numerics", RQ.RECOMMEND_REGENERATE), r)
        self.assertIsNone(r["agent_class"])
        self.assertTrue(any("read as the numerics claim" in x for x in r["reasons"]), r["reasons"])
        self.assertTrue(any("splitk_4 (candidate) 64/64 bit-exact" in x and "smallest comparison 64" in x
                            for x in r["reasons"]), r["reasons"])
        self.assertEqual(r["evidence"]["min_total"], 64)
        # invalid evidence without a class stays numerics_suspect (no claim, nothing proven)
        bad = RQ.classify(g, self._evidence(schema="x"), None)
        self.assertEqual((bad["failure_class"], bad["recommendation"]), ("numerics_suspect", None))
        # evidence never overrides a structural class
        self.assertEqual(RQ.classify(self._gate(GATE_SEED_R1, "seed.json"), self._evidence(), None)["failure_class"], "weights")

    def test_pass_with_a_guard_refusal_is_not_a_pass(self):
        # review: the workflow turns such a PASS into guard_refused in memory; the file on disk still says ok:true
        self.assertEqual(RQ.gate_class({"ok": True, "guard": {"runtime": [{"admitted": False}]}})[0], "guard")
        lay = {"ok": True, "guard": {"runtime": [{"admitted": True},
                                                 {"admitted": False, "problems": ["layout: desc: kv stride"]}]}}
        self.assertEqual(RQ.gate_class(lay)[0], "layout")
        self.assertEqual(RQ.gate_class({"ok": True, "guard": {"runtime": [{"admitted": True}]}}), ("pass", []))
        r = RQ.classify(self._gate({"ok": True, "guard": {"runtime": [{"admitted": False}]}}), None, "numerics")
        self.assertEqual(r["failure_class"], "guard")

    def test_error_accumulation_is_numerics_without_evidence(self):
        r = RQ.classify(self._gate(dict(GATE_FIX1_R1, category="error_accumulation")))
        self.assertEqual((r["gate_class"], r["failure_class"], r["recommendation"]),
                         ("numerics", "numerics", RQ.RECOMMEND_REGENERATE))

    def test_structural_classes_unchanged(self):
        cases = [
            (dict(GATE_FIX1_R1, category="guard_refused", guard={"runtime": [
                {"leg": "l1", "rank": 0, "admitted": False, "problems": ["layout: desc: kv stride 192 != 256"]}]}), "layout"),
            (dict(GATE_FIX1_R1, category="guard_refused", guard={"runtime": [
                {"leg": "l1", "rank": 0, "admitted": False, "problems": ["framework: installed vllm 0.34"]}]}), "guard"),
            (dict(GATE_FIX1_R1, category="compile", feedback=["category: compile", "SyntaxError"]), "compile"),
            (dict(GATE_FIX1_R1, category="hang"), "hang"), (dict(GATE_FIX1_R1, category="census"), "census"),
            (dict(GATE_FIX1_R1, category="hollow"), "hollow"), (dict(GATE_FIX1_R1, category="resources"), "resources"),
            (dict(GATE_FIX1_R1, no_verdict=True), "no_verdict"),
            ({"ok": True, "category": None}, "pass"),
        ]
        for i, (g, want) in enumerate(cases):
            r = RQ.classify(self._gate(g, f"g{i}.json"), self._evidence(), "numerics")
            self.assertEqual(r["failure_class"], want, (g.get("category"), r))
            self.assertIsNone(r["recommendation"])
        # a PASS that the guard refused somewhere (the workflow's guard_refused) is not a pass
        r = RQ.classify(self._gate(dict(GATE_FIX1_R1, ok=True, category=None, guard={"runtime": [
            {"leg": "census", "rank": 1, "admitted": False, "problems": ["weights: no w13"]}]}), "gp.json"))
        self.assertEqual(r["failure_class"], "guard")  # the gate JSON says ok, but a refusal is never a pass (review fix)
        self.assertEqual(RQ.classify(None)["failure_class"], "unknown")

    def test_evidence_rules(self):
        g = self._gate(GATE_FIX1_R1)
        bad = {
            "schema": dict(schema="mk.other/1"),
            "no old kernel": dict(hypotheses=[{"name": "c", "role": "candidate", "bit_exact": 64, "total": 64}], chosen="c"),
            "no candidate": dict(hypotheses=[{"name": "o", "role": "old_kernel", "bit_exact": 1, "total": 64}],
                                 verdict="not_matched"),
            "counts": dict(hypotheses=[{"name": "o", "role": "old_kernel", "bit_exact": 70, "total": 64},
                                       {"name": "splitk_4", "role": "candidate", "bit_exact": 64, "total": 64}]),
            "matched not exact": dict(hypotheses=[{"name": "o", "role": "old_kernel", "bit_exact": 1, "total": 64},
                                                  {"name": "splitk_4", "role": "candidate", "bit_exact": 63, "total": 64}]),
            "no kernel change": dict(kernel_change=None),
            "no source": dict(native_source=[]),
            "captured missing": dict(captured={"path": "/nonexistent/x.pt", "what": "w"}),
            "verdict": dict(verdict="maybe"),
            "bool counts": dict(hypotheses=[{"name": "o", "role": "old_kernel", "bit_exact": True, "total": 64},
                                            {"name": "splitk_4", "role": "candidate", "bit_exact": 64, "total": 64}]),
        }
        for why, over in bad.items():
            r = RQ.classify(g, self._evidence(**over), "numerics")
            self.assertFalse(r["evidence"]["ok"], why)
            self.assertEqual(r["failure_class"], "numerics_unproven", why)
        nm = RQ.check_evidence(self._evidence(verdict="not_matched", chosen=None, kernel_change=None,
                                              hypotheses=[{"name": "o", "role": "old_kernel", "bit_exact": 43, "total": 64},
                                                          {"name": "a", "role": "candidate", "bit_exact": 50, "total": 64},
                                                          {"name": "b", "role": "candidate", "bit_exact": 60, "total": 64}]))
        self.assertTrue(nm["ok"], nm)
        self.assertEqual((nm["verdict"], nm["best"]), ("not_matched", "b"))
        p = os.path.join(self.root, "notjson.json")
        with open(p, "w") as fh:
            fh.write("{")
        self.assertFalse(RQ.check_evidence(p)["ok"])

    def test_cli_and_read_only(self):
        g = self._gate(GATE_FIX1_R1)
        ev = self._evidence()
        before = {f: open(os.path.join(self.root, f), "rb").read() for f in os.listdir(self.root)}
        out = os.path.join(self.root, "rn", "classify_r1.json")
        p = subprocess.run([sys.executable, os.path.join(_SCRIPTS, "requalify.py"), "classify", "--gate", g,
                            "--evidence", ev, "--agent-class", "numerics", "--out", out],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        d = json.loads(p.stdout)
        self.assertEqual((d["schema"], d["failure_class"], d["recommendation"]),
                         (RQ.CLASSIFY_SCHEMA, "numerics", "regenerate from scratch"))
        with open(out) as fh:
            self.assertEqual(json.load(fh)["failure_class"], "numerics")
        for f, b in before.items():
            with open(os.path.join(self.root, f), "rb") as fh:
                self.assertEqual(fh.read(), b, f)


class CapturedPathTest(unittest.TestCase):
    """W6 evidence: captured.path names the native outputs; a list / glob / brace pattern of several files is fine,
    every entry must match an existing file (found on the first d_r1-copy GPU run: a brace list was rejected)."""

    def test_patterns(self):
        import tempfile as _t
        d = _t.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, True)
        for f in ("dbg_mhc.rank0.pt", "dbg_mhc.rank1.pt", "dbg_mhc.rank2.pt", "dbg_mhc.rank3.pt", "dbg_s0.rank0.pt",
                  "dbg_ffn_a.rank0.pt"):
            open(os.path.join(d, f), "w").close()
        ok = f"{d}/dbg_mhc.rank{{0..3}}.pt, dbg_s0.rank0.pt, dbg_ffn_*.rank0.pt (driver scratch/dbg_rank.py)"
        self.assertEqual(RQ.captured_missing(ok), [])
        self.assertEqual(RQ.captured_missing([f"{d}/dbg_ffn_*.rank0.pt", f"{d}/dbg_mhc.rank{{0,1}}.pt"]), [])
        self.assertEqual(RQ.captured_missing(f"{d}/dbg_mhc.rank{{0..4}}.pt"), [f"{d}/dbg_mhc.rank4.pt"])
        self.assertEqual(RQ.captured_missing(f"{d}/dbg_mhc.rank0.pt, nope.pt"), ["nope.pt"])
        self.assertEqual(RQ.captured_missing(f"{d}/x_*.pt"), [f"{d}/x_*.pt"])
        # review fixes: commas inside a note / a brace list, the expansion cap, files only, no trivial entries
        self.assertEqual(RQ.captured_missing(f"{d}/dbg_s0.rank0.pt (made by dbg_rank.py, dbg_launch.py)"), [])
        self.assertEqual(RQ.captured_missing(f"{d}/dbg_mhc.rank{{0, 1}}.pt"), [])
        self.assertIn("beyond", RQ.captured_missing(f"{d}/dbg_mhc.rank{{0..99999999}}.pt")[0])
        self.assertEqual(len(RQ.captured_missing(d)), 1)                     # a directory is not a captured file
        self.assertIn("names no file", RQ.captured_missing("/*")[0])
        self.assertIn("relative", RQ.captured_missing("dbg_s0.rank0.pt")[0])

if __name__ == "__main__":
    unittest.main()
