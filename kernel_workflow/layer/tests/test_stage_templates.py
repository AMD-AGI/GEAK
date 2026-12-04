"""CPU tests of stage_templates.py: a stage's template request, derived, rendered and filled."""

import ast
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import stage_templates as ST  # noqa: E402


def _op_model(op):
    spec = importlib.util.spec_from_file_location(f"_t_op_model_{op}", os.path.join(ST.TEMPLATES, op, "op_model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ROPE_SHAPE = "gqa8_bf16_gptj_w2"
DEPLOY = {"gfx": "gfx942", "model_dtype": "bf16", "kv_cache_dtype": "auto", "head_size_qk": 128,
          "block_size": 16, "kv_cache_stride": [16 * 2 * 256, 16 * 256, 256, 1], "rotary_dim": 128,
          "is_neox_style": False, "rope_kind": "plain", "custom_ops": ["none"], "compiled": True}


class StageTemplatesTest(unittest.TestCase):
    def setUp(self):
        self.M = _op_model("rope_kv")
        self.ospec = dict(self.M.op_spec(ROPE_SHAPE, width=2), widths=[1, 2, 4], stage="qk_rope")
        self.meta = {"gfx": "gfx942", "framework": {"name": "vllm"}}
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def st(self, **req):
        return {"id": "qk_rope", "template": dict({"op": "rope_kv"}, **req)}

    def test_library_lists_finished_templates_only(self):
        lib = ST.available()
        self.assertIn("rope_kv", lib)
        self.assertIn("decode_attention", lib)
        for op in lib:
            for f in ST.TEMPLATE_FILES:
                self.assertTrue(os.path.isfile(os.path.join(ST.TEMPLATES, op, f)), (op, f))

    def test_no_request_is_no_match(self):
        self.assertIsNone(ST.match({"id": "x"}, self.ospec, self.meta))
        sec = ST.authoring(None, "/t")
        self.assertIn("No op template was derived", sec)
        self.assertIn("`rope_kv`", sec)

    def test_explicit_op_params_derive_at_every_width(self):
        m = ST.match(self.st(op_params=self.M.op_params(ROPE_SHAPE)), self.ospec, self.meta)
        self.assertTrue(m["ok"], m["reasons"])
        self.assertEqual(sorted(m["estimate"]), ["1", "2", "4"])
        self.assertEqual(m["params"]["WIDTH"], 1)
        self.assertIsNone(m["backend"])
        self.assertEqual(m["sha256"], ST.version("rope_kv")["sha256"])
        sec = ST.authoring(m, "/tasks/qk_rope")
        for s in ("`rope_kv` fits this stage", "fill --task /tasks/qk_rope --workspace $WORKSPACE",
                  "given by the Contract", "`N_Q_HEADS=8`"):
            self.assertIn(s, sec)

    VM = [{"table": "vllm/TRITON_ATTN_DIFFKV", "op": "rope_kv", "stages": ["qk_rope"],
           "framework": {"verdict": "mismatch", "table_commit": "f09d5e30c",
                         "task_src_commit": "5aea30579ad672c3c35be43112b7a1f7b293a09e",
                         "task_version": "0.34.1rc1.dev173+g5aea30579.rocm100"},
           "packages": [{"package": "aiter", "verdict": "mismatch", "table": "0.1.26", "task": "0.1.29.post1"}]}]

    def test_version_mismatch_marks_every_table_derived_param(self):
        req = self.st(backend="vllm/TRITON_ATTN_DIFFKV", deploy=DEPLOY, op_params={"kv_scale": "div"})
        plain = ST.match(req, self.ospec, self.meta)
        m = ST.match(req, self.ospec, self.meta, version_mismatch=self.VM)
        self.assertTrue(m["ok"], m["reasons"])
        self.assertEqual((m["op_params"], m["params"]), (plain["op_params"], plain["params"]))
        weak = m["backend"]["unverified"]
        self.assertNotIn("kv_scale", weak)                       # given explicitly (e.g. by fit-params)
        self.assertEqual(set(weak), set(plain["op_params"]) - {"kv_scale"})
        for k, v in weak.items():
            self.assertEqual(v, plain["backend"]["unverified"].get(k, ["version_mismatch"]))
        self.assertEqual(m["backend"]["version_mismatch"]["table"], "vllm/TRITON_ATTN_DIFFKV")
        sec = ST.authoring(m, "/t")
        self.assertIn("version_mismatch", sec)
        self.assertIn("f09d5e30c", sec)
        self.assertIn("5aea30579ad6", sec)
        self.assertIn("aiter 0.1.29.post1", sec)
        self.assertIn("fit-params", sec)
        # the source_read line lists only the source_read keys
        line = next(ln for ln in sec.splitlines() if ln.startswith("- resting only on facts read from source"))
        for k in plain["backend"]["unverified"]:
            self.assertIn(f"`{k}`", line)
        # the version line lists every table-derived key, the source_read ones included; not the explicit one
        vline = next(ln for ln in sec.splitlines() if ln.startswith("- version_mismatch:"))
        listed = vline.split("unverified for these versions: ", 1)[1].split(". ", 1)[0]
        self.assertTrue(plain["backend"]["unverified"])
        self.assertEqual(listed, ", ".join(f"`{k}`" for k in sorted(weak)))
        self.assertNotIn("`kv_scale`", vline)

    def test_version_mismatch_of_another_table_or_none_changes_nothing(self):
        req = self.st(backend="vllm/TRITON_ATTN_DIFFKV", deploy=DEPLOY)
        plain = ST.match(req, self.ospec, self.meta)
        other = [dict(self.VM[0], op="decode_attention")]
        for vm in (None, [], other):
            with self.subTest(vm=vm):
                m = ST.match(req, self.ospec, self.meta, version_mismatch=vm)
                self.assertEqual(m, plain)
                self.assertEqual(ST.authoring(m, "/t"), ST.authoring(plain, "/t"))
                self.assertNotIn("version_mismatch", ST.authoring(m, "/t"))

    def test_backend_table_resolves_and_flags_source_read_params(self):
        m = ST.match(self.st(backend="vllm/TRITON_ATTN_DIFFKV", deploy=DEPLOY), self.ospec, self.meta)
        self.assertTrue(m["ok"], m["reasons"])
        self.assertEqual(m["backend"]["backend"], "vllm/TRITON_ATTN_DIFFKV")
        self.assertEqual(m["op_params"]["rope_style"], "gptj")
        self.assertTrue(m["backend"]["unverified"])
        self.assertIn("resting only on facts read from source", ST.authoring(m, "/t"))
        over = ST.match(self.st(backend="TRITON_ATTN_DIFFKV", deploy=DEPLOY, op_params={"kv_scale": "div"}),
                        self.ospec, self.meta)
        self.assertEqual(over["op_params"]["kv_scale"], "div")
        self.assertIn("kv_scale", over["backend"]["overridden"])
        self.assertNotIn("kv_scale", over["backend"]["unverified"])

    def test_refusals_carry_reasons(self):
        d = dict(DEPLOY)
        d.pop("gfx")
        m = ST.match(self.st(backend="vllm/TRITON_ATTN_DIFFKV", deploy=d), self.ospec, self.meta)
        self.assertFalse(m["ok"])
        self.assertIn("deploy is missing ['gfx']", m["reasons"][0])
        m = ST.match(self.st(backend="vllm/TRITON_ATTN_DIFFKV",
                             deploy=dict(DEPLOY, custom_ops=["all"], use_aiter=True, aiter_triton_rope=True)),
                     self.ospec, self.meta)
        self.assertFalse(m["ok"])
        self.assertTrue(any("out of the template's scope" in r for r in m["reasons"]), m["reasons"])
        m = ST.match({"id": "x", "template": {"op": "softmax"}}, self.ospec, self.meta)
        self.assertIn("no op template 'softmax'", m["reasons"][0])
        renamed = json.loads(json.dumps(self.ospec))
        renamed["inputs"][0]["name"] = "query_states"
        m = ST.match(self.st(op_params=self.M.op_params(ROPE_SHAPE)), renamed, self.meta)
        self.assertFalse(m["ok"])
        self.assertTrue(all(r.startswith("width ") for r in m["reasons"]))
        sec = ST.authoring(m, "/t")
        self.assertIn("was requested but does not fit", sec)
        self.assertIn("Do not `fill` it", sec)
        self.assertIn("op_templates/rope_kv/template.md", sec)

    def test_reference_ops(self):
        self.assertEqual(ST.reference_ops({"id": "qkv_proj", "reference_templates": ["linear", "nope"]}), ["linear"])
        self.assertEqual(ST.reference_ops({"id": "attn", "native_op": "paged decode attention"}), ["decode_attention"])
        self.assertEqual(ST.reference_ops({"id": "q_rope"}), ["rope_kv"])
        self.assertEqual(ST.reference_ops({"id": "silu_mul", "native_op": "SiluAndMul"}), [])
        refused = {"op": "rope_kv", "ok": False, "reasons": ["x"]}
        self.assertEqual(ST.reference_ops({"id": "qk_rope", "reference_templates": ["linear"]}, refused)[0], "rope_kv")
        sec = ST.authoring(None, "/t", ["linear"])
        self.assertIn("Reference templates for this stage", sec)
        self.assertIn("op_templates/linear/stage_linear.py", sec)
        self.assertNotIn("Reference templates", ST.authoring(None, "/t"))

    def test_with_section_replaces_in_place(self):
        text = "# A\n\n## The stage\nx\n\n## Write exactly these files\ny\n"
        once = ST.with_section(text, ST.authoring(None, "/t"))
        self.assertLess(once.index(ST.HEADING), once.index("## Write exactly these files"))
        m = ST.match(self.st(op_params=self.M.op_params(ROPE_SHAPE)), self.ospec, self.meta)
        twice = ST.with_section(once, ST.authoring(m, "/t"))
        self.assertEqual(twice.count(ST.HEADING), 1)
        self.assertIn("fits this stage", twice)
        self.assertTrue(twice.endswith("## Write exactly these files\ny\n"))

    def test_fill_writes_the_renamed_template_and_guards_authored_files(self):
        m = ST.match(self.st(op_params=self.M.op_params(ROPE_SHAPE)), self.ospec, self.meta)
        task, ws = os.path.join(self.tmp, "task"), os.path.join(self.tmp, "ws")
        os.makedirs(task)
        json.dump(dict(self.ospec, template=m), open(os.path.join(task, "op_spec.json"), "w"))
        os.makedirs(os.path.join(ws, "kernel_src"))
        with open(os.path.join(ws, "kernel_src", "mk_stage.py"), "w") as fh:
            fh.write('def run(layer, **inputs):\n    raise NotImplementedError("stub")\n')
        r = ST.fill(task, ws)
        self.assertTrue(r["ok"], r["problems"])
        dev = open(os.path.join(ws, "kernel_src", "stage_qk_rope.py")).read()
        ast.parse(dev)
        self.assertIn("def stage_qk_rope(", dev)
        self.assertNotIn("stage_rope_kv", dev)
        entry = open(os.path.join(ws, "kernel_src", "mk_stage.py")).read()
        self.assertIn("stage_qk_rope", entry)
        self.assertNotIn("stage_rope_kv", entry)
        self.assertTrue(os.path.isdir(os.path.join(ws, "kernel_src", "mk_runtime")))
        again = ST.fill(task, ws)
        self.assertFalse(again["ok"])
        self.assertIn("--force", again["problems"][0])
        self.assertTrue(ST.fill(task, ws, force=True)["ok"])
        stale = dict(m, sha256="000000000000")
        json.dump(dict(self.ospec, template=stale), open(os.path.join(task, "op_spec.json"), "w"))
        self.assertIn("changed since the task was built", ST.fill(task, ws, force=True)["problems"][0])


if __name__ == "__main__":
    unittest.main()
