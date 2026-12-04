"""CPU tests of handback.py pack / check (design v3 §7) on a synthesized layer task, contract and accept report.

The --gpu part is exercised with its unittest / fuse_gate runs replaced (the variant tasks are built for real)."""

import contextlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from unittest import mock

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
sys.path.insert(0, _SCRIPTS)

import cases_vllm as CV  # noqa: E402
import freeze_layer as FL  # noqa: E402
import fuse_gate as FG  # noqa: E402
import handback as HB  # noqa: E402

KIND = "toy_kind"
ADAPTER = '''"""Candidate adapter."""
import os
import sys

from toyfw.layer import ToyLayer as _Base


class MkToyLayer(_Base):
    def forward(self, x):
        return super().forward(x)
'''
KERNEL = "import flydsl\n\n\n@flyc.kernel\ndef mk_toy(x):\n    pass\n"


def _w(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        if isinstance(obj, str):
            fh.write(obj)
        else:
            json.dump(obj, fh, indent=1)


def _r(path):
    with open(path) as fh:
        return json.load(fh)


def cases_py(widths, ctxs):
    """The cases.py the Freeze writes for this task (freeze_layer.render_cases)."""
    return FL.render_cases({"kind": KIND, "target": "toyfw.layer:ToyDecoderLayer", "prefix": "model.layers.3",
                            "contexts": list(ctxs), "widths": list(widths)})


def spec_of(task):
    """The SPEC dict of ``task``/cases.py (the one-line JSON render_cases writes)."""
    with open(os.path.join(task, "cases.py")) as fh:
        m = re.search(r"^SPEC = (.*)$", fh.read(), re.M)
    return json.loads(m.group(1))


def manifest(widths, ctxs):
    cases, k = [], 0
    for w in widths:
        for c in ctxs:
            cases.append({"sig": f"w{w}_ctx{c}", "regime": "decode", "width": w, "ctx": c, "steps": 7, "seeds": [k],
                          "roles": ["timing", "correctness"]})
            k += 1
    return {"schema": "mk.ut_manifest/1", "dims": ["regime", "width", "ctx"], "seed": 0, "input_source": "prefix",
            "layer_cases": cases, "sequence": {"steps": 5, "min_steps": 4, "from": cases[0]["sig"]},
            "eager_per_sig": 2, "inputs": {"tokens": {"kind": "random_ids", "lo": 1000, "hi": 30000}},
            "weights_source": "checkpoint",
            "workload": {"weighting": "uniform", "weights": {c["sig"]: 0.25 for c in cases}, "evidence": "uniform"},
            "multi_rank": {"tp": 2, "required_gpu_count": 2}}


class HandbackBase(unittest.TestCase):
    def setUp(self):
        # handback imports contract_aliases / task_scaffold / ut_manifest lazily from scripts/; importing mp_harness
        # (another test module does, e.g. test_fuse_gate at collection) strips scripts/ from sys.path (its
        # unittest.py guard), so put it back for each test
        if _SCRIPTS not in sys.path:
            sys.path.insert(0, _SCRIPTS)
        self.d = tempfile.mkdtemp(prefix="handback_")
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        self.eval = os.path.join(self.d, "eval")
        self.task = os.path.join(self.eval, "layers", KIND)
        self.contract = os.path.join(self.eval, "contracts", KIND)
        self.meta = {
            "layer_kind": KIND, "tp": 2, "widths": [1, 2, 4], "context_buckets": [1024, 2048], "layer_indices": [3, 7],
            "representative_index": 3, "tol": 0.02, "numerics": {"layer_tol": 0.02},
            "candidate_bind": {"kind": "rebind", "target": "toyfw.layer:ToyLayer", "impl_module": "mk_adapter",
                               "impl_attr": "MkToyLayer", "file": "kernel_src/mk_adapter.py"},
            "target_callable": "toyfw.layer:ToyLayer.forward", "framework": {"name": "vllm"},
            "regime": {"framework": "vllm", "kv_cache_dtype": "auto", "serve_flags": ["--tensor-parallel-size", "2"],
                       "env": {}},
            "loaded_formats": {"params": {"w_qkv": [[8, 8], "torch.bfloat16", [8, 1]],
                                          "w_o": [[8, 8], "torch.float8_e4m3fn", [8, 1]]}},
            "ut_mode": "lite", "input_source": "prefix"}
        _w(os.path.join(self.task, "meta.json"), self.meta)
        _w(os.path.join(self.task, "facts", "kv.json"),
           {"caches": [{"key": "model.layers.3.self_attn.attn", "block_size": 16, "kv_cache_dtype": "bfloat16"}]})
        _w(os.path.join(self.task, "facts", "layer.json"), {"out": {"shape": [2, 8], "dtype": "torch.bfloat16"}})
        _w(os.path.join(self.task, "ut_manifest.json"), manifest([1, 2, 4], [1024, 2048]))
        _w(os.path.join(self.task, "run", "ut_result.json"),
           {"schema": "mk.layer_ut_result/1", "status": "frozen", "task_sha256": "t" * 64, "manifest_sha256": "m" * 64,
            "tol": 0.02, "required_gpu_count": 2, "ut_mode": "lite", "input_source": "prefix"})
        _w(os.path.join(self.task, "run", "requested_kernel.json"), {"level": "layer", "required_gpu_count": 2})
        _w(os.path.join(self.task, "unittest.py"), "print('stub')\n")
        _w(os.path.join(self.task, "cases.py"), cases_py([1, 2, 4], [1024, 2048]))
        _w(os.path.join(self.task, "kernel_src", "mk_adapter.py"), ADAPTER)
        _w(os.path.join(self.task, "kernel_src", f"mk_{KIND}.py"), KERNEL)
        _w(os.path.join(self.task, "kernel_src", "mk_kv_layout.json"), {"cache": "contract"})
        _w(os.path.join(self.contract, "stages.json"),
           {"widths": [1, 2], "stages": [{"id": "norm", "native_op": "rms_norm"}, {"id": "attn", "native_op": "attention"}],
            "numerics": {"layer_tol": 0.02}})
        self.refusals = [{"what": "LoRA adapters", "reason": "the fused GEMMs have no LoRA path", "fallback": "native"}]
        _w(os.path.join(self.contract, "refusals.json"), {"schema": "mk_refusals/1", "refusals": self.refusals})
        self.accept = os.path.join(self.eval, "optimize", KIND, "walkback")
        self.install_winner()
        self.out = os.path.join(self.eval, "deliverables", "toy", "handback")

    def install_winner(self):
        """walkback.json whose winner (wb0) is what the task's kernel_src holds now."""
        sha = FG.tree_sha(os.path.join(self.task, "kernel_src"))
        gate = os.path.join(self.accept, "wb0", "gate.json")
        _w(gate, {"ok": True, "phase": "optimize", "quick": False, "static_only": False, "layer_kind": KIND,
                  "task_dir": self.task, "kernel_src_sha": sha, "speedup": 1.8, "launches_per_layer": 1,
                  "native_launches_per_layer": 23, "problems": [], "warnings": [],
                  "checks": {"oracle": True, "shape": True, "static": True,
                             "l1": {"correctness": "PASS", "speedup": 1.8}, "hollow": {"correctness": "FAIL"}},
                  "checked_at": 1.0})
        installed = {"ok": True, "task_dir": self.task, "workspace": os.path.join(self.accept, "wb0", "workspace"),
                     "gate": gate, "phase": "optimize", "kernel_src_sha": sha, "speedup": 1.8, "installed_at": 2.0}
        _w(os.path.join(self.accept, "walkback.json"),
           {"ok": True, "task_dir": self.task, "winner": {"label": "worktree", "ok": True, "gate": gate},
            "walked_back": 0, "reached_seed": False, "tried": [], "installed": installed})
        return sha

    def pack(self, **kw):
        return HB.pack(self.task, self.eval, self.accept, self.out, **kw)

    def check(self, **kw):
        return HB.check(self.out, self.task, **kw)


class PackTest(HandbackBase):
    def test_pack_then_check_passes(self):
        r = self.pack()
        self.assertTrue(r["ok"], r["problems"])
        for f in ("kernel_src/mk_adapter.py", "support.json", "init.py", "ut_result.json", "notes.md", "handback.json"):
            self.assertTrue(os.path.isfile(os.path.join(self.out, f)), f)
        c = self.check()
        self.assertTrue(c["ok"], c["problems"])
        self.assertEqual(c["refusals_added"], [])
        self.assertFalse(c["lhbnc"]["lhbnc"])

    def test_support_json(self):
        self.pack()
        s = _r(os.path.join(self.out, "support.json"))
        tmpl = _r(os.path.join(HB.TEMPLATE_DIR, "support.json"))
        # exactly the KF keys, in the KF order, then the V3 extension keys (HB.SUPPORT_EXT_TYPES)
        self.assertEqual(list(s), list(tmpl) + ["framework", "kv_layout"])
        self.assertEqual(s["phases"], ["decode"])
        self.assertEqual(s["widths"], [1, 2])                     # contract widths ∩ frozen widths
        self.assertEqual(s["max_context"], 2048)
        self.assertEqual((s["tp"], s["ep"], s["layers"]), ([2], [1], [3, 7]))
        self.assertEqual(s["required_gpu_count"], s["tp"][0])
        self.assertEqual(s["required_gpu_count"], 2)
        self.assertEqual(list(tmpl)[list(tmpl).index("ep") + 1], "required_gpu_count")   # template key, next to tp/ep
        self.assertEqual(s["dtypes"]["activations"], "bfloat16")
        self.assertEqual(s["dtypes"]["weights_params"], "bfloat16, float8_e4m3fn")
        self.assertIn("bfloat16, page 16", s["dtypes"]["kv_cache"])
        for w in ("prefill / extend", "width not in [1, 2]", "tp != 2", "context > 2048", "LoRA adapters"):
            self.assertIn(w, s["refusals"])
        man = _r(os.path.join(self.out, "handback.json"))
        self.assertEqual([r for r in man["refusals"] if r["source"] == "contract"],
                         [dict(r, source="contract") for r in self.refusals])

    def test_ut_result_records_the_kernel_src_sha(self):
        r = self.pack()
        ut = _r(os.path.join(self.out, "ut_result.json"))
        self.assertEqual(ut["kernel_src_sha256"], FG.tree_sha(os.path.join(self.out, "kernel_src")))
        self.assertEqual(ut["kernel_src_sha256"], r["kernel_src_sha256"])
        self.assertEqual((ut["status"], ut["correctness"], ut["speedup"], ut["speedup_vs"]), ("PASS", "PASS", 1.8, "native"))
        self.assertEqual(ut["task"]["task_sha256"], "t" * 64)
        self.assertEqual(ut["launches_per_layer"], 1)
        self.assertEqual(ut["required_gpu_count"], 2)                 # top level, = support.json's
        self.assertEqual(ut["task"]["required_gpu_count"], 2)         # the task's run/ut_result.json pin

    def test_manifest_hashes_and_sources(self):
        self.pack()
        man = _r(os.path.join(self.out, "handback.json"))
        self.assertEqual(man["schema"], HB.HANDBACK_SCHEMA)
        self.assertEqual(set(man["files"]), set(HB._files(self.out)) - {"handback.json"})
        for rel, sha in man["files"].items():
            self.assertEqual(sha, HB._sha(os.path.join(self.out, rel)))
        self.assertEqual(man["sources"]["kernel_src"]["accepted"], "walkback installed")
        self.assertEqual(man["sources"]["support.json"]["contract"], self.contract)

    def test_init_py_is_a_warm_up_calling_prepare(self):
        self.pack()
        with open(os.path.join(self.out, "init.py")) as fh:
            src = fh.read()
        self.assertIn("def prepare(ctx)", src)
        self.assertIn(f'importlib.import_module("mk_{KIND}")', src)
        # runs: the kernel module's own prepare(ctx) is called when it has one
        _w(os.path.join(self.d, "probe", "kernel_src", f"mk_{KIND}.py"), "def prepare(ctx):\n    return ('warm', ctx)\n")
        _w(os.path.join(self.d, "probe", "init.py"), src)
        ns = {"__file__": os.path.join(self.d, "probe", "init.py")}
        exec(compile(src, ns["__file__"], "exec"), ns)
        try:
            self.assertEqual(ns["prepare"](7), ("warm", 7))
        finally:
            sys.modules.pop(f"mk_{KIND}", None)
            sys.path.remove(os.path.join(self.d, "probe", "kernel_src"))

    def test_notes_follow_the_template(self):
        self.pack()
        with open(os.path.join(self.out, "notes.md")) as fh:
            notes = fh.read()
        for h in HB._template_headings():
            self.assertIn(f"## {h}", notes)
        self.assertIn("`norm`: rms_norm", notes)
        self.assertIn("LoRA adapters", notes)
        self.assertIn("§7.3 #3", notes)
        self.assertIn("§7.3 #5", notes)

    def test_pack_needs_the_refusals(self):
        os.remove(os.path.join(self.contract, "refusals.json"))
        r = self.pack()
        self.assertFalse(r["ok"])
        self.assertIn("refusals.json", " ".join(r["problems"]))
        self.assertFalse(os.path.exists(self.out))

    def test_pack_refuses_a_kernel_src_changed_after_install(self):
        _w(os.path.join(self.task, "kernel_src", f"mk_{KIND}.py"), KERNEL + "# edited\n")
        r = self.pack()
        self.assertFalse(r["ok"])
        self.assertIn("changed since it was installed", " ".join(r["problems"]))

    def test_pack_refuses_a_gate_of_another_kernel_src(self):
        gate = os.path.join(self.accept, "wb0", "gate.json")
        g = _r(gate)
        _w(gate, dict(g, kernel_src_sha="0" * 64))
        r = self.pack()
        self.assertFalse(r["ok"])
        self.assertIn("not the installed", " ".join(r["problems"]))
        _w(gate, dict(g, quick=True))
        self.assertIn("not a passing full check", " ".join(self.pack()["problems"]))

    def test_pack_falls_back_to_the_installed_seed(self):
        """walkback installed nothing: the fuse install record of the seed in the task is the accepted state."""
        sha = FG.tree_sha(os.path.join(self.task, "kernel_src"))
        wb = _r(os.path.join(self.accept, "walkback.json"))
        _w(os.path.join(self.accept, "walkback.json"), dict(wb, ok=False, winner=None, installed=None, reached_seed=True))
        self.assertFalse(self.pack()["ok"])
        fgate = os.path.join(self.eval, "fuse", KIND, "gate.json")
        _w(fgate, dict(_r(os.path.join(self.accept, "wb0", "gate.json")), phase="fuse", speedup=0.4))
        _w(os.path.join(self.eval, "fuse", KIND, "install.json"),
           {"ok": True, "task_dir": self.task, "gate": fgate, "kernel_src_sha": sha, "phase": "fuse", "speedup": 0.4})
        r = self.pack()
        self.assertTrue(r["ok"], r["problems"])
        self.assertIn("fused seed", r["accepted"])
        self.assertEqual(_r(os.path.join(self.out, "ut_result.json"))["phase"], "fuse")
        self.assertTrue(self.check()["ok"])

    def test_pack_route_direct_with_the_gate_as_accept(self):
        """route=direct, no lane: --accept is the direct gate.json; its install.json sits next to it."""
        sha = FG.tree_sha(os.path.join(self.task, "kernel_src"))
        shutil.rmtree(self.accept)
        ddir = os.path.join(self.eval, "direct", KIND)
        dgate = os.path.join(ddir, "gate.json")
        _w(dgate, {"ok": True, "phase": "direct", "quick": False, "static_only": False, "layer_kind": KIND,
                   "task_dir": self.task, "kernel_src_sha": sha, "speedup": 1.3, "launches_per_layer": 1,
                   "checks": {"l1": {"correctness": "PASS"}}})
        _w(os.path.join(ddir, "install.json"),
           {"ok": True, "task_dir": self.task, "gate": dgate, "kernel_src_sha": sha, "phase": "direct", "speedup": 1.3})
        r = HB.pack(self.task, self.eval, dgate, self.out)
        self.assertTrue(r["ok"], r["problems"])
        self.assertIn(os.path.join(ddir, "install.json"), r["accepted"])
        self.assertEqual(_r(os.path.join(self.out, "ut_result.json"))["phase"], "direct")
        self.assertTrue(self.check()["ok"])
        # an empty walkback dir as --accept: the direct record is still found by the eval_dir glob
        os.makedirs(self.accept)
        _w(os.path.join(self.accept, "walkback.json"), {"ok": False, "installed": None, "reached_seed": True})
        r = self.pack()
        self.assertTrue(r["ok"], r["problems"])
        self.assertIn("direct", r["accepted"])

    def test_pack_finds_an_earlier_winner_under_the_accept_dir(self):
        """a resumed Optimize: walkback.json installed nothing this time, the earlier winner's record is wb<i>/install.json."""
        sha = FG.tree_sha(os.path.join(self.task, "kernel_src"))
        wb = _r(os.path.join(self.accept, "walkback.json"))
        _w(os.path.join(self.accept, "walkback.json"), dict(wb, installed=None, winner=None))
        _w(os.path.join(self.accept, "wb0", "install.json"), dict(wb["installed"], kernel_src_sha=sha))
        r = self.pack()
        self.assertTrue(r["ok"], r["problems"])
        self.assertIn(os.path.join(self.accept, "wb0", "install.json"), r["accepted"])

    def test_pack_without_any_matching_install_record(self):
        """no winner and no install record of what the task holds: pack fails, writes nothing."""
        wb = _r(os.path.join(self.accept, "walkback.json"))
        _w(os.path.join(self.accept, "walkback.json"), dict(wb, ok=False, winner=None, installed=None, reached_seed=True))
        # records that do not match: another task, another sha, not ok
        for route, rec in (("fuse", dict(wb["installed"], task_dir=os.path.join(self.d, "other"))),
                           ("direct", dict(wb["installed"], kernel_src_sha="0" * 64))):
            _w(os.path.join(self.eval, route, KIND, "install.json"), rec)
        _w(os.path.join(self.accept, "install.json"), dict(wb["installed"], ok=False))
        r = self.pack()
        self.assertFalse(r["ok"])
        self.assertIn("no install record of the kernel_src installed in the task", " ".join(r["problems"]))
        self.assertFalse(os.path.exists(self.out))

    def test_cli(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = HB.main(["pack", "--task", self.task, "--eval-dir", self.eval, "--accept", self.accept, "--out", self.out])
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertTrue(json.loads(buf.getvalue().strip().splitlines()[-1])["ok"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = HB.main(["check", "--handback", self.out, "--task", self.task])
        out = json.loads(buf.getvalue().strip().splitlines()[-1])
        self.assertEqual((rc, out["ok"], out["problems"], out["refusals_added"]), (0, True, [], []))


class CheckFailuresTest(HandbackBase):
    def setUp(self):
        super().setUp()
        self.assertTrue(self.pack()["ok"])

    def problems(self):
        r = self.check()
        self.assertFalse(r["ok"])
        return " ".join(r["problems"])

    def rehash(self):
        """Re-record handback.json's file hashes (an edit the manifest alone would not catch)."""
        p = os.path.join(self.out, "handback.json")
        man = _r(p)
        man["files"] = {rel: HB._sha(os.path.join(self.out, rel)) for rel in HB._files(self.out) if rel != "handback.json"}
        _w(p, man)

    def test_kernel_src_hash_mismatch(self):
        with open(os.path.join(self.out, "kernel_src", f"mk_{KIND}.py"), "a") as fh:
            fh.write("# changed after the gate\n")
        p = self.problems()
        self.assertIn("files changed since pack", p)
        self.assertIn("the result is not of this kernel_src", p)
        self.rehash()
        p = self.problems()
        self.assertNotIn("files changed since pack", p)
        self.assertIn("the result is not of this kernel_src", p)

    def test_swapped_kernel_src_with_a_rewritten_ut_result(self):
        """kernel_src swapped, ut_result.json's sha and handback.json rewritten to match: the named gate catches it."""
        with open(os.path.join(self.out, "kernel_src", f"mk_{KIND}.py"), "a") as fh:
            fh.write("# swapped after the gate\n")
        up = os.path.join(self.out, "ut_result.json")
        _w(up, dict(_r(up), kernel_src_sha256=FG.tree_sha(os.path.join(self.out, "kernel_src"))))
        self.rehash()
        p = self.problems()
        self.assertNotIn("the result is not of this kernel_src", p)
        self.assertIn("ut_result.json gate", p)
        self.assertIn("the handback's kernel_src is", p)

    def test_ut_result_gate_not_a_full_pass_or_gone(self):
        gate = _r(os.path.join(self.out, "ut_result.json"))["gate"]
        g = _r(gate)
        _w(gate, dict(g, quick=True))
        self.assertIn("not a passing full check", self.problems())
        os.remove(gate)
        c = self.check()
        self.assertTrue(c["ok"], c["problems"])
        self.assertIn("is gone", " ".join(c["warnings"]))

    def test_ut_result_placeholder_or_failed(self):
        shutil.copy(os.path.join(HB.TEMPLATE_DIR, "ut_result.json"), os.path.join(self.out, "ut_result.json"))
        self.rehash()
        self.assertIn("template placeholder", self.problems())

    def test_missing_file(self):
        os.remove(os.path.join(self.out, "init.py"))
        p = self.problems()
        self.assertIn("missing ['init.py']", p)

    def test_adapter_class_and_parent(self):
        ad = os.path.join(self.out, "kernel_src", "mk_adapter.py")
        for src, needle in ((ADAPTER.replace("class MkToyLayer", "class MkOther"), "defines no top-level class MkToyLayer"),
                            (ADAPTER.replace("from toyfw.layer import ToyLayer as _Base",
                                             "from toyfw.other import ToyLayer as _Base"), "not toyfw.layer:ToyLayer"),
                            (ADAPTER.replace("(_Base)", "(object)"), "not toyfw.layer:ToyLayer")):
            with self.subTest(needle=needle):
                _w(ad, src)
                self.rehash()
                self.assertIn(needle, self.problems())
        _w(ad, "import toyfw.layer as L\n\n\nclass MkToyLayer(L.ToyLayer):\n    pass\n")
        self.rehash()
        self.assertEqual([x for x in self.check()["problems"] if "adapter" in x], [])

    def test_support_json_must_match_freeze_params_and_refusals(self):
        p = os.path.join(self.out, "support.json")
        s = _r(p)
        for bad, needle in ((dict(s, widths=[1, 2, 8]), "support.json widths"),
                            (dict(s, tp=[4]), "support.json tp"),
                            (dict(s, refusals=[x for x in s["refusals"] if x != "LoRA adapters"]), "refusals lack"),
                            (dict(s, extra=1), "keys outside the KF template"),
                            ({k: v for k, v in s.items() if k != "ep"}, "no 'ep'"),
                            (dict(s, max_context="2048"), "max_context is str"),
                            ({k: v for k, v in s.items() if k != "required_gpu_count"}, "no 'required_gpu_count'"),
                            (dict(s, required_gpu_count=4), "support.json required_gpu_count 4 != 2"),
                            (dict(s, required_gpu_count=True), "required_gpu_count is bool"),
                            (dict(s, required_gpu_count="2"), "required_gpu_count is str"),
                            (dict(s, required_gpu_count=0), "required_gpu_count 0 < 1"),
                            (dict(s, required_gpu_count=4), "is not the world size"),
                            (dict(s, ep=[2]), "is not the world size")):
            with self.subTest(needle=needle):
                _w(p, bad)
                self.rehash()
                self.assertIn(needle, self.problems())

    def test_ut_result_required_gpu_count_must_equal_support(self):
        p = os.path.join(self.out, "ut_result.json")
        ut = _r(p)
        for bad, needle in (({k: v for k, v in ut.items() if k != "required_gpu_count"},
                             "ut_result.json: no 'required_gpu_count'"),
                            (dict(ut, required_gpu_count=4), "ut_result.json required_gpu_count 4 != support.json's 2"),
                            (dict(ut, required_gpu_count=None), "ut_result.json required_gpu_count None"),
                            (dict(ut, required_gpu_count=True), "ut_result.json required_gpu_count True")):
            with self.subTest(needle=needle):
                _w(p, bad)
                self.rehash()
                self.assertIn(needle, self.problems())

    def test_requested_kernel_json_must_agree_with_support(self):
        rk = os.path.join(self.task, "run", "requested_kernel.json")
        _w(rk, {"level": "layer", "required_gpu_count": 4})
        self.assertIn("support.json required_gpu_count 2 != 4 (task run/requested_kernel.json)", self.problems())
        os.remove(rk)                     # no run/requested_kernel.json: only the freeze params bind
        r = self.check()
        self.assertTrue(r["ok"], r["problems"])

    def test_a_handback_packed_before_required_gpu_count_fails(self):
        for f in ("support.json", "ut_result.json"):
            p = os.path.join(self.out, f)
            _w(p, {k: v for k, v in _r(p).items() if k != "required_gpu_count"})
        self.rehash()
        p = self.problems()
        self.assertIn("support.json: no 'required_gpu_count'", p)
        self.assertTrue(self.pack()["ok"])                  # a re-pack fixes it
        r = self.check()
        self.assertTrue(r["ok"], r["problems"])

    def test_contract_refusal_added_after_pack_is_caught(self):
        _w(os.path.join(self.contract, "refusals.json"),
           {"schema": "mk_refusals/1", "refusals": self.refusals + [{"what": "fp8 KV", "reason": "r", "fallback": "native"}]})
        self.assertIn("refusals lack ['fp8 KV']", self.problems())


class KfStepTypeTest(HandbackBase):
    """K3: the KF step types from-kf did not freeze (freeze_spec kf.excluded_step_types) are refusals by their KF
    names (source kf, fallback native), derived the same way by check; recorded in ut_result.json when non-empty; a
    non-decode case left in the task is refused by pack."""

    XS = ["prefill_chunk", "target_verify"]

    def exclude(self, xs=None):
        xs = self.XS if xs is None else xs
        _w(os.path.join(self.task, "freeze_spec.json"),
           {"kind": KIND, "kf": {"cases": [{"sig": "decode_w1_ctx1024", "step_type": "decode", "width": 1,
                                             "context": 1024, "weight": 0.5}],
                                  "excluded_step_types": xs,
                                  "excluded_cases": [{"sig": f"{x}_w2_ctx2048", "step_type": x, "width": 2,
                                                      "context": 2048, "weight": 0.25, "reason": "r"} for x in xs]}})
        run = _r(os.path.join(self.task, "run", "ut_result.json"))
        if xs:
            run["excluded_step_types"] = xs
        _w(os.path.join(self.task, "run", "ut_result.json"), run)

    def test_refusals_per_excluded_step_type_and_check(self):
        self.exclude()
        r = self.pack()
        self.assertTrue(r["ok"], r["problems"])
        s = _r(os.path.join(self.out, "support.json"))
        self.assertEqual(s["phases"], ["decode"])
        for w in ["prefill / extend"] + self.XS:
            self.assertIn(w, s["refusals"])
        recs = [x for x in _r(os.path.join(self.out, "handback.json"))["refusals"] if x["source"] == "kf"]
        self.assertEqual([x["what"] for x in recs], self.XS)
        self.assertEqual({x["fallback"] for x in recs}, {"native"})
        with open(os.path.join(self.out, "notes.md")) as fh:
            self.assertIn("- target_verify: KF step_type not frozen", fh.read())
        ut = _r(os.path.join(self.out, "ut_result.json"))
        self.assertEqual((ut["excluded_step_types"], ut["task"]["excluded_step_types"]), (self.XS, self.XS))
        c = self.check()
        self.assertTrue(c["ok"], c["problems"])
        # dropping one is caught: check derives the refusals from the task's freeze_spec.json the same way
        p = os.path.join(self.out, "support.json")
        _w(p, dict(s, refusals=[x for x in s["refusals"] if x != "target_verify"]))
        CheckFailuresTest.rehash(self)
        c = self.check()
        self.assertFalse(c["ok"])
        self.assertIn("refusals lack ['target_verify']", " ".join(c["problems"]))

    def test_nothing_excluded_adds_nothing(self):
        for xs in (None, []):
            with self.subTest(xs=xs):
                if xs is not None:
                    self.exclude(xs)
                self.assertTrue(self.pack()["ok"])
                recs = _r(os.path.join(self.out, "handback.json"))["refusals"]
                self.assertEqual([x for x in recs if x["source"] == "kf"], [])
                ut = _r(os.path.join(self.out, "ut_result.json"))
                self.assertNotIn("excluded_step_types", ut)
                self.assertNotIn("excluded_step_types", ut["task"])
                self.assertEqual(sorted(ut["task"]), ["baseline_noise", "input_source", "manifest_sha256",
                                                      "required_gpu_count", "status", "task_sha256", "tol", "ut_mode"])
                self.assertTrue(self.check()["ok"])

    def test_freeze_refusals_default_is_unchanged(self):
        self.assertEqual(HB.freeze_refusals(["decode"], [1], 2048, 2),
                         HB.freeze_refusals(["decode"], [1], 2048, 2, None, []))
        rs = HB.freeze_refusals(["decode"], [1], 2048, 2, None, ["draft"])
        self.assertEqual([r for r in rs if r["source"] == "kf"][0]["what"], "draft")

    def test_pack_refuses_a_non_decode_case(self):
        self.exclude()
        spec = _r(os.path.join(self.task, "freeze_spec.json"))
        spec["kf"]["cases"][0]["step_type"] = "target_verify"
        _w(os.path.join(self.task, "freeze_spec.json"), spec)
        r = self.pack()
        self.assertFalse(r["ok"])
        self.assertIn("non-decode case ('target_verify') reached handback pack", " ".join(r["problems"]))
        self.assertFalse(os.path.exists(self.out))
        os.remove(os.path.join(self.task, "freeze_spec.json"))
        man = _r(os.path.join(self.task, "ut_manifest.json"))
        man["layer_cases"][1]["regime"] = "prefill"
        _w(os.path.join(self.task, "ut_manifest.json"), man)
        r = self.pack()
        self.assertFalse(r["ok"])
        self.assertIn("non-decode case ('prefill') reached handback pack", " ".join(r["problems"]))
        self.assertFalse(os.path.exists(self.out))


class GuardHandbackTest(HandbackBase):
    """V3: support.json framework / kv_layout, the framework refusal, init.py's guard.prepare, notes, check."""

    FW = {"name": "vllm", "version": "0.32.1rc1.dev602+g5d35ce393.rocm100", "commit": "5d35ce393",
          "src_commit": "f09d5e30c35862c19a17dd1706147d29d1f7c4f4", "image_digest": "sha256:0c03"}

    def setUp(self):
        super().setUp()
        self.meta["framework"] = dict(self.FW)
        _w(os.path.join(self.task, "meta.json"), self.meta)
        ks = os.path.join(self.task, "kernel_src")
        _w(os.path.join(ks, "mk_kv_layout.json"), {"cache": "contract", "why": "R5", "block_size": 16})
        _w(os.path.join(ks, "mk_guard.json"), {"schema": "mk.guard/1", "framework": dict(self.FW),
                                              "tensors": {"attn": {"role": "cache", "dtype": ["torch.uint8"]}},
                                              "weights": []})
        shutil.copytree(FG.SS.RUNTIME_DIR, os.path.join(ks, "mk_runtime"), ignore=shutil.ignore_patterns("__pycache__"))
        _w(os.path.join(ks, "mk_adapter.py"), ADAPTER.replace(
            "        return super().forward(x)",
            "        if not guard.admit(self, _KS, lambda: {}):\n            return super().forward(x)\n        return x").replace(
            "from toyfw.layer", "_KS = os.path.dirname(os.path.abspath(__file__))\nfrom mk_runtime import guard\nfrom toyfw.layer"))
        self.install_winner()
        r = self.pack()
        self.assertTrue(r["ok"], r["problems"])
        self.s = _r(os.path.join(self.out, "support.json"))

    def test_support_extension_keys_and_refusal(self):
        self.assertEqual(self.s["framework"], self.FW)
        self.assertEqual(self.s["kv_layout"], {"cache": "contract", "block_size": 16,
                                               "runtime_check": {"attn": {"role": "cache", "dtype": ["torch.uint8"]}}})
        self.assertIn("vllm other than 0.32.1rc1.dev602+g5d35ce393.rocm100", self.s["refusals"])
        man = _r(os.path.join(self.out, "handback.json"))
        self.assertEqual(man["sources"]["support.json"]["kv_layout"],
                         ["kernel_src/mk_kv_layout.json", "kernel_src/mk_guard.json"])
        rec = next(r for r in man["refusals"] if r["what"].startswith("vllm other than"))
        self.assertEqual((rec["fallback"], rec["source"]), ("native", "freeze"))
        c = self.check()
        self.assertTrue(c["ok"], c["problems"])
        self.assertEqual([w for w in c["warnings"] if "guard" in w], [])

    def test_pre_u5_guard_without_weights_is_a_warning(self):
        p = os.path.join(self.out, "kernel_src", "mk_guard.json")
        d = _r(p)
        bind = {"file": "kernel_src/mk_adapter.py"}
        self.assertEqual(HB.guard_problems(self.out, bind, self.s), ([], []))
        d.pop("weights")
        _w(p, d)
        problems, warnings = HB.guard_problems(self.out, bind, self.s)
        self.assertEqual(problems, [])
        self.assertEqual(len(warnings), 1)
        self.assertIn("declares no weights", warnings[0])

    def test_init_py_runs_guard_prepare(self):
        with open(os.path.join(self.out, "init.py")) as fh:
            src = fh.read()
        self.assertIn("guard.prepare(_KS, ctx)", src)
        with open(os.path.join(self.out, "notes.md")) as fh:
            notes = fh.read()
        self.assertIn("built and checked on vllm 0.32.1rc1.dev602+g5d35ce393.rocm100", notes)
        self.assertIn("MK_ALLOW_FRAMEWORK_MISMATCH=1", notes)
        # U3.2: the integrator is told to require the engagement line
        self.assertIn("the integrator requires the `engaged` line of every TP worker in the serving log", notes)
        # runs: guard.prepare sees the installed framework (patched) against support.json / mk_guard.json
        from importlib import metadata
        ns = {"__file__": os.path.join(self.out, "init.py")}
        saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "mk_runtime" or k.startswith("mk_runtime.")}
        sys.modules[f"mk_{KIND}"] = type(sys)(f"mk_{KIND}")      # the fused kernel module (needs flydsl): a stub
        try:
            err = io.StringIO()
            with mock.patch.object(metadata, "version", return_value="0.40.0+gdeadbeef1"), \
                    contextlib.redirect_stderr(err):
                exec(compile(src, ns["__file__"], "exec"), ns)
                ns["prepare"](None)
            self.assertIn("[mk_guard] REFUSED framework", err.getvalue())
            G = sys.modules["mk_runtime.guard"]
            self.assertEqual(G.status()["framework"][os.path.join(self.out, "kernel_src")]["status"], "mismatch")
        finally:
            for k in [k for k in sys.modules if k == "mk_runtime" or k.startswith("mk_runtime.")]:
                sys.modules.pop(k, None)
            sys.modules.update(saved)
            sys.modules.pop(f"mk_{KIND}", None)
            sys.path.remove(os.path.join(self.out, "kernel_src"))

    def rehash(self):
        p = os.path.join(self.out, "handback.json")
        man = _r(p)
        man["files"] = {rel: HB._sha(os.path.join(self.out, rel)) for rel in HB._files(self.out) if rel != "handback.json"}
        _w(p, man)

    def test_check_compares_the_extension_keys(self):
        p = os.path.join(self.out, "support.json")
        kl = json.loads(json.dumps(self.s["kv_layout"]))
        kl["block_size"] = 32
        for bad, needle in ((dict(self.s, framework=dict(self.FW, version="0.40.0")), "support.json framework"),
                            (dict(self.s, kv_layout=kl), "support.json kv_layout"),
                            ({k: v for k, v in self.s.items() if k != "framework"}, "no 'framework'"),
                            (dict(self.s, kv_layout=[]), "kv_layout is list"),
                            (dict(self.s, extra=1), "keys outside the KF template ['extra']")):
            with self.subTest(needle=needle):
                _w(p, bad)
                self.rehash()
                r = self.check()
                self.assertFalse(r["ok"])
                self.assertIn(needle, " ".join(r["problems"]))
        # the stamp in support.json differs from kernel_src/mk_guard.json's: also a guard problem
        _w(p, dict(self.s, framework=dict(self.FW, version="0.40.0")))
        self.rehash()
        self.assertIn("guard: kernel_src/mk_guard.json framework", " ".join(self.check()["problems"]))

    def test_adapter_without_admit_is_a_warning(self):
        _w(os.path.join(self.out, "kernel_src", "mk_adapter.py"), ADAPTER)
        p = os.path.join(self.out, "ut_result.json")
        _w(p, dict(_r(p), kernel_src_sha256=FG.tree_sha(os.path.join(self.out, "kernel_src"))))
        self.rehash()
        r = self.check()
        self.assertIn("does not call mk_runtime.guard.admit", " ".join(r["warnings"]))
        self.assertFalse(any("guard" in x for x in r["problems"]), r["problems"])


class LhbncTest(HandbackBase):
    def assert_lhbnc_fails(self, backend_source):
        r = self.pack()
        self.assertTrue(r["ok"], r["problems"])          # pack writes the refusal; check fails
        self.assertTrue(r["lhbnc"])
        s = _r(os.path.join(self.out, "support.json"))
        self.assertIn("attention backend ROCM_ATTN (LHBNC KV layout)", s["refusals"])
        c = self.check()
        self.assertFalse(c["ok"])
        self.assertEqual([x["what"] for x in c["refusals_added"]], ["attention backend ROCM_ATTN (LHBNC KV layout)"])
        self.assertEqual(c["refusals_added"][0]["fallback"], "native")
        self.assertIn("LHBNC", " ".join(c["problems"]))
        self.assertEqual(c["lhbnc"]["backend_source"], backend_source)

    def set_regime(self, **kw):
        self.meta["regime"].update(kw)
        _w(os.path.join(self.task, "meta.json"), self.meta)

    def test_rocm_attn_in_the_regime(self):
        self.set_regime(serve_flags=["--attention-backend", "ROCM_ATTN"])
        self.assert_lhbnc_fails("meta.regime.serve_flags --attention-backend")

    def test_rocm_attn_in_the_capture_log(self):
        log = os.path.join(self.eval, "capture", KIND, "server.log")
        _w(log, "INFO [rocm.py:894] Using AttentionType.DECODER. Overriding with ROCM_ATTN out of potential backends: "
                "['ROCM_ATTN', 'TRITON_ATTN'].\n")
        self.assert_lhbnc_fails(log)

    def test_rocm_attn_in_the_contract_draft(self):
        _w(os.path.join(self.contract, "draft_report.json"), {"backends": {"attn_raw": "ROCM_ATTN", "attn_table": "vllm/ROCM_ATTN"}})
        self.assert_lhbnc_fails(os.path.join(self.contract, "draft_report.json"))

    def test_block_outermost_backend_passes(self):
        self.set_regime(attn_backend="ROCM_AITER_UNIFIED_ATTN")
        self.pack()
        c = self.check()
        self.assertTrue(c["ok"], c["problems"])
        self.assertEqual(c["lhbnc"]["backend"], "ROCM_AITER_UNIFIED_ATTN")

    def test_a_recorded_layout_wins(self):
        self.set_regime(attn_backend="ROCM_ATTN", kv_cache_layout="LBHNC")   # e.g. a hybrid-spec model (MiMo)
        self.pack()
        self.assertTrue(self.check()["ok"])
        self.set_regime(attn_backend="TRITON_ATTN", kv_cache_layout="LHBNC")
        self.pack()
        self.assertFalse(self.check()["ok"])

    def test_no_kv_cache_no_refusal(self):
        self.set_regime(attn_backend="ROCM_ATTN")
        _w(os.path.join(self.task, "facts", "kv.json"), {"caches": [{"key": "x", "status": "no_cache"}]})
        self.pack()
        self.assertTrue(self.check()["ok"])

    def test_unknown_backend_warns(self):
        self.pack()
        c = self.check()
        self.assertTrue(c["ok"])
        self.assertIn("could not decide", " ".join(c["warnings"]))


class GpuPartTest(HandbackBase):
    """check --gpu with the unittest and fuse_gate runs replaced: the variant tasks and the verdicts."""

    def setUp(self):
        super().setUp()
        self.assertTrue(self.pack()["ok"])
        self.work = os.path.join(self.d, "gpu_work")

    def run_gpu(self, run_result, gate_result):
        seen = {}

        def run(d, log):
            seen["fallback"] = d
            return dict(run_result, log=log)

        def gate(d, out):
            seen["boundary"] = d
            return gate_result
        meta = _r(os.path.join(self.task, "meta.json"))
        support = _r(os.path.join(self.out, "support.json"))
        r = HB.gpu_check(self.out, self.task, meta, support, self.work, run=run, gate=gate)
        return r, seen

    def test_variants_and_pass(self):
        before = {rel: HB._sha(os.path.join(self.task, rel)) for rel in HB._files(self.task)}
        r, seen = self.run_gpu({"correctness": "PASS"}, {"ok": True, "launches_per_layer": 1})
        self.assertEqual(r["problems"], [])
        self.assertEqual((r["fallback"]["width"], r["fallback"]["ctx"]), (4, 1024))   # frozen, not supported
        self.assertEqual((r["boundary"]["widths"], r["boundary"]["ctxs"]), ([1, 2], [1024, 2048]))
        fm = _r(os.path.join(seen["fallback"], "meta.json"))
        self.assertEqual(r["fallback"]["ctxs"], [1024, 2048])                                  # both extreme buckets
        self.assertEqual((fm["widths"], fm["context_buckets"], fm["tol"]), ([4], [1024, 2048], HB.FALLBACK_TOL))
        self.assertEqual([c["sig"] for c in _r(os.path.join(seen["fallback"], "ut_manifest.json"))["layer_cases"]],
                         ["w4_ctx1024", "w4_ctx2048"])
        bm = _r(os.path.join(seen["boundary"], "ut_manifest.json"))
        self.assertEqual([c["sig"] for c in bm["layer_cases"]], ["w1_ctx1024", "w1_ctx2048", "w2_ctx1024", "w2_ctx2048"])
        self.assertEqual(_r(os.path.join(seen["boundary"], "meta.json"))["tol"], 0.02)
        self.assertEqual(FG.tree_sha(os.path.join(seen["boundary"], "kernel_src")),
                         FG.tree_sha(os.path.join(self.out, "kernel_src")))
        after = {rel: HB._sha(os.path.join(self.task, rel)) for rel in HB._files(self.task)}
        self.assertEqual(before, after)                 # the frozen task is never written

    def test_variant_cases_spec_follows_meta_and_manifest(self):
        """X1: the variant's cases.py SPEC (what DecoderCases.sigs() iterates) is the variant's widths x contexts,
        the same as its meta and ut_manifest; the frozen cases.py is untouched."""
        frozen = open(os.path.join(self.task, "cases.py")).read()
        _, seen = self.run_gpu({"correctness": "PASS"}, {"ok": True, "launches_per_layer": 1})
        for leg in ("fallback", "boundary"):
            with self.subTest(leg=leg):
                d = seen[leg]
                spec, meta = spec_of(d), _r(os.path.join(d, "meta.json"))
                man = _r(os.path.join(d, "ut_manifest.json"))["layer_cases"]
                self.assertEqual(spec["widths"], meta["widths"])
                self.assertEqual(spec["contexts"], meta["context_buckets"])
                self.assertEqual(sorted((c["width"], c["ctx"]) for c in man),
                                 sorted((w, c) for w in spec["widths"] for c in spec["contexts"]))
                self.assertEqual({k: v for k, v in spec.items() if k not in ("widths", "contexts")},
                                 {k: v for k, v in spec_of(self.task).items() if k not in ("widths", "contexts")})
                self.assertFalse(os.path.samefile(os.path.join(d, "cases.py"), os.path.join(self.task, "cases.py")))
                self.assertEqual(open(os.path.join(d, "cases.py")).read(),
                                 cases_py(meta["widths"], meta["context_buckets"]))
        self.assertEqual(spec_of(seen["fallback"])["widths"], [4])
        self.assertEqual(spec_of(seen["boundary"])["contexts"], [1024, 2048])
        self.assertEqual(open(os.path.join(self.task, "cases.py")).read(), frozen)

    def test_variant_cache_is_always_a_real_empty_dir(self):
        """X1 F5: the variant always has its own real, empty cache/ (the fuse_gate legs share the live reference
        only through it), whether the frozen task has no cache/, a cache dir or a cache link; the frozen task's
        cache is never touched."""
        ks = os.path.join(self.out, "kernel_src")
        ext = os.path.join(self.d, "ext_cache")
        os.makedirs(ext)
        _w(os.path.join(ext, "ref.rank0.x.pt"), "REF")
        for how in ("none", "dir", "link"):
            with self.subTest(frozen_cache=how):
                c = os.path.join(self.task, "cache")
                if os.path.islink(c):
                    os.unlink(c)
                shutil.rmtree(c, ignore_errors=True)
                if how == "dir":
                    os.makedirs(c)
                    _w(os.path.join(c, "ref.rank0.y.pt"), "FROZEN")
                elif how == "link":
                    os.symlink(ext, c)
                dst = HB.build_variant(self.task, ks, os.path.join(self.d, f"var_{how}"), [1], [1024])
                vc = os.path.join(dst, "cache")
                self.assertTrue(os.path.isdir(vc) and not os.path.islink(vc))
                self.assertEqual(os.listdir(vc), [])
                if how == "none":
                    self.assertFalse(os.path.lexists(c))
                elif how == "dir":
                    self.assertEqual(os.listdir(c), ["ref.rank0.y.pt"])
                else:
                    self.assertEqual(os.readlink(c), ext)
                self.assertEqual(os.listdir(ext), ["ref.rank0.x.pt"])
                # a leg copy (fuse_gate.copy_ws) links the variant's cache: a build there writes into the variant
                leg = FG.copy_ws(dst, os.path.join(self.d, f"leg_{how}"))
                self.assertEqual(os.path.realpath(os.path.join(leg, "cache")), os.path.realpath(vc))

    def test_hand_written_cases_problem_names_the_cause(self):
        _w(os.path.join(self.task, "cases.py"), "def setup(h, meta, rank, world):\n    pass\n")
        r, _ = self.run_gpu({"correctness": "PASS"}, {"ok": True, "launches_per_layer": 1})
        self.assertEqual(len(r["problems"]), 1)
        self.assertTrue(r["problems"][0].startswith(
            "gpu: could not build the variant tasks: cases.py has no Freeze-rendered SPEC line ("), r["problems"])

    def test_variant_sigs_against_a_manifest_only_reference(self):
        """X1 (W6 'no captured step at width 1, context 1024'): the live reference of a UT-lite variant holds only
        its manifest's (width, ctx) steps; DecoderCases built from the variant's SPEC finds a step for every sig.
        With the frozen SPEC (the old build_variant left cases.py alone) the same reference raises."""
        _, seen = self.run_gpu({"correctness": "PASS"}, {"ok": True, "launches_per_layer": 1})

        def sigs(spec, d):
            man = _r(os.path.join(d, "ut_manifest.json"))["layer_cases"]
            ref = {"steps": [{"extra": {"kv_window": [{"seq_len": c["ctx"] + 1 + k}] * c["width"]}}
                             for c in man for k in range(c["steps"])]}
            dc = CV.DecoderCases(d, **spec)
            dc.env = type("Env", (), {"ref": ref})()
            return [(s, w, c) for s, w, c, _ in dc.sigs()]
        for leg in ("fallback", "boundary"):
            with self.subTest(leg=leg):
                d = seen[leg]
                man = _r(os.path.join(d, "ut_manifest.json"))["layer_cases"]
                self.assertEqual(sorted(sigs(spec_of(d), d)), sorted((c["sig"], c["width"], c["ctx"]) for c in man))
                with self.assertRaisesRegex(RuntimeError, "no captured step at width"):
                    sigs(spec_of(self.task), d)

    def test_variant_cases_render_identity(self):
        """Re-rendering the SPEC literal is the Freeze's own rendering: same widths / contexts give the same bytes,
        other widths / contexts the bytes render_cases writes for them."""
        text = cases_py([1, 2, 4], [1024, 2048])
        self.assertEqual(HB.variant_cases(text, [1, 2, 4], [1024, 2048]), text)
        self.assertEqual(HB.variant_cases(cases_py([4], [1024]), [1, 2, 4], [1024, 2048]), text)
        self.assertEqual(HB.variant_cases(text, [2], [1024]), cases_py([2], [1024]))
        self.assertEqual(HB.variant_cases(text, [1, 4], [1024, 2048]), cases_py([1, 4], [1024, 2048]))

    def test_hand_written_cases_cannot_build_the_variant(self):
        for text in ("def setup(h, meta, rank, world):\n    pass\n",
                     "SPEC = dict(target='x', prefix='y', contexts=[1], widths=[1])\n",
                     'SPEC = {"target": "x", "contexts": [1], "widths": [1]}\n'):
            with self.subTest(text=text[:30]):
                with self.assertRaises(ValueError):
                    HB.variant_cases(text, [1], [1024])
        os.remove(os.path.join(self.task, "cases.py"))
        r, _ = self.run_gpu({"correctness": "PASS"}, {"ok": True, "launches_per_layer": 1})
        self.assertIn("could not build the variant tasks", " ".join(r["problems"]))
        _w(os.path.join(self.task, "cases.py"), "SPEC = {\n  'widths': [1]}\n")
        r, _ = self.run_gpu({"correctness": "PASS"}, {"ok": True, "launches_per_layer": 1})
        self.assertIn("could not build the variant tasks", " ".join(r["problems"]))

    def test_variant_takes_this_trees_replay_fixes(self):
        """A variant whose vendored cases_sglang.py is the base copy (the frozen tasks' = this tree's vendored copy)
        takes variant_harness/cases_sglang.py, the variant-only replay fix (handback GLM-5.3 dense width-5 fallback:
        the frozen cases_sglang.py replayed a DSA row on another physical layout than its live reference); the
        manifest's generator identity follows; the frozen task and this tree's vendored copy are never written."""
        base, fix = os.path.join(_SCRIPTS, "cases_sglang.py"), os.path.join(HB.VARIANT_HARNESS, "cases_sglang.py")
        base_sha = HB._sha(base)
        shutil.copy2(base, os.path.join(self.task, "cases_sglang.py"))
        man = _r(os.path.join(self.task, "ut_manifest.json"))
        man["generator"] = {"sglang": {"script": "prefix_live_sglang.py", "version": "1",
                                       "files": {"cases_sglang.py": HB._sha(os.path.join(self.task, "cases_sglang.py")),
                                                 "layer_capture_sglang.py": "l" * 64}}}
        _w(os.path.join(self.task, "ut_manifest.json"), man)
        before = {rel: HB._sha(os.path.join(self.task, rel)) for rel in HB._files(self.task)}
        r, seen = self.run_gpu({"correctness": "PASS"}, {"ok": True, "launches_per_layer": 1})
        self.assertEqual(r["problems"], [])
        for leg in ("fallback", "boundary"):
            with self.subTest(leg=leg):
                d = seen[leg]
                self.assertEqual(HB._sha(os.path.join(d, "cases_sglang.py")), HB._sha(fix))
                files = _r(os.path.join(d, "ut_manifest.json"))["generator"]["sglang"]["files"]
                self.assertEqual(files, {"cases_sglang.py": HB._sha(fix), "layer_capture_sglang.py": "l" * 64})
                self.assertIn(f"variant {leg}: harness cases_sglang.py from this tree's variant_harness/",
                              " ".join(r["warnings"]))
        self.assertEqual(before, {rel: HB._sha(os.path.join(self.task, rel)) for rel in HB._files(self.task)})
        self.assertEqual(HB._sha(base), base_sha)

    def test_the_fix_is_derived_from_the_vendored_copy(self):
        """The vendored cases_sglang.py (what task_scaffold vendors, verify_freeze / stage_scaffold / prefix_live_sglang
        pin) is the base the variant-only fix was derived from (VARIANT_FIXES), and the fix is not vendored: a change
        of either without the other fails here, not silently in a variant."""
        for n, base in HB.VARIANT_FIXES.items():
            with self.subTest(n=n):
                self.assertEqual(HB._sha(os.path.join(_SCRIPTS, n)), base)
                self.assertNotEqual(HB._sha(os.path.join(HB.VARIANT_HARNESS, n)), base)
                self.assertEqual(os.path.realpath(HB._vendored_sources()[n]), os.path.realpath(os.path.join(_SCRIPTS, n)))
        self.assertEqual(HB.VARIANT_REFRESH, tuple(HB.VARIANT_FIXES))

    # The variant-only fixed files' bytes as GPU-validated (handback check --gpu on glm53 dense, fallback exact at
    # 1e-12): 'git show 303a010a:kernel_workflow/layer/scripts/cases_sglang.py'. Editing a fixed file without
    # re-validating it on GPU fails here instead of silently running unvalidated bytes in every variant.
    _VALIDATED_FIXES = {"cases_sglang.py": "6cb44aa138c6c18afd4fbfe89f72232550d799baac3e9ffe780520262a3fdb3b"}

    def test_the_fixed_files_are_the_gpu_validated_bytes(self):
        self.assertEqual(set(self._VALIDATED_FIXES), set(HB.VARIANT_FIXES))
        for n, sha in self._VALIDATED_FIXES.items():
            with self.subTest(n=n):
                self.assertEqual(HB._sha(os.path.join(HB.VARIANT_HARNESS, n)), sha)

    def test_variant_keeps_a_frozen_harness_that_is_not_this_trees(self):
        """Never a mix: when another vendored harness file differs from this tree's, the variant keeps the frozen
        copies (and says so)."""
        shutil.copy2(os.path.join(_SCRIPTS, "cases_sglang.py"), os.path.join(self.task, "cases_sglang.py"))
        _w(os.path.join(self.task, "fw_sglang.py"), "# another older copy\n")
        r, seen = self.run_gpu({"correctness": "PASS"}, {"ok": True, "launches_per_layer": 1})
        self.assertEqual(r["problems"], [])
        self.assertEqual(HB._sha(os.path.join(seen["fallback"], "cases_sglang.py")),
                         HB._sha(os.path.join(_SCRIPTS, "cases_sglang.py")))
        self.assertIn("keeps the frozen task's cases_sglang.py", " ".join(r["warnings"]))
        self.assertIn("fw_sglang.py", " ".join(r["warnings"]))

    def test_variant_keeps_a_cases_sglang_the_fix_was_not_derived_from(self):
        """A frozen cases_sglang.py other than the base (an older or newer vendoring): the fixed file may not apply to
        it, so the variant keeps it (and says so)."""
        _w(os.path.join(self.task, "cases_sglang.py"), "# the frozen task's older copy\n")
        r, seen = self.run_gpu({"correctness": "PASS"}, {"ok": True, "launches_per_layer": 1})
        self.assertEqual(r["problems"], [])
        self.assertEqual(open(os.path.join(seen["fallback"], "cases_sglang.py")).read(),
                         "# the frozen task's older copy\n")
        self.assertIn("cases_sglang.py is not the base copy variant_harness/cases_sglang.py was derived from",
                      " ".join(r["warnings"]))

    def test_variant_keeps_the_base_when_this_trees_copy_moved_on(self):
        """This tree's vendored cases_sglang.py is no longer the fix's base (edited without re-deriving the fix): a
        task still on the old base keeps it rather than take a fix of another file."""
        _w(os.path.join(self.task, "cases_sglang.py"), "# the old base\n")
        old = HB._sha(os.path.join(self.task, "cases_sglang.py"))
        with mock.patch.dict(HB.VARIANT_FIXES, {"cases_sglang.py": old}):
            r, seen = self.run_gpu({"correctness": "PASS"}, {"ok": True, "launches_per_layer": 1})
        self.assertEqual(r["problems"], [])
        self.assertEqual(HB._sha(os.path.join(seen["fallback"], "cases_sglang.py")), old)
        self.assertIn("this tree's cases_sglang.py is no longer the base copy", " ".join(r["warnings"]))

    def test_variant_of_a_fixed_harness_is_unchanged(self):
        shutil.copy2(os.path.join(HB.VARIANT_HARNESS, "cases_sglang.py"), os.path.join(self.task, "cases_sglang.py"))
        r, seen = self.run_gpu({"correctness": "PASS"}, {"ok": True, "launches_per_layer": 1})
        self.assertNotIn("harness", " ".join(r["warnings"]))
        self.assertEqual(HB.refresh_harness(seen["fallback"]), ([], None))

    def test_variant_of_a_task_without_cases_sglang_is_unchanged(self):
        r, seen = self.run_gpu({"correctness": "PASS"}, {"ok": True, "launches_per_layer": 1})
        self.assertNotIn("harness", " ".join(r["warnings"]))
        self.assertFalse(os.path.exists(os.path.join(seen["fallback"], "cases_sglang.py")))

    def test_fallback_not_native(self):
        r, _ = self.run_gpu({"correctness": "FAIL"}, {"ok": True, "launches_per_layer": 1})
        self.assertIn("is not native byte for byte", " ".join(r["problems"]))

    def test_boundary_not_the_monokernel(self):
        r, _ = self.run_gpu({"correctness": "PASS"}, {"ok": True, "launches_per_layer": 9})
        self.assertIn("launches per layer at the support boundary", " ".join(r["problems"]))
        r, _ = self.run_gpu({"correctness": "PASS"}, {"ok": False, "problems": ["census: launches native kernels"]})
        self.assertIn("did not run", " ".join(r["problems"]))

    def test_boundary_problems_all_recorded_with_count(self):
        """F4 (information only): every boundary problem in gpu.boundary.problems; the problem line keeps the
        first 3 and says how many there are; a hollow leg without a verdict is a warning, the verdict unchanged."""
        probs = [f"census: native rank {r}: killed: rank 0 exited 1 first (log x)" for r in range(8)]
        hollow = {"correctness": None, "exit": 1, "log": "hollow.log",
                  "incomplete": "x" * 2000 + "RuntimeError: no captured step at width 1, context 20480\n"}
        g = {"ok": False, "problems": probs, "warnings": ["w0"],
             "checks": {"hollow": hollow, "census": {"exit": 0, "out": "census_out"}}}
        r, _ = self.run_gpu({"correctness": "PASS"}, g)
        self.assertEqual(r["boundary"]["problems"], probs)
        self.assertEqual(len(r["problems"]), 1)
        line = r["problems"][0]
        self.assertTrue(line.startswith("gpu boundary: the MonoKernel did not run (or failed)"), line)
        self.assertIn(probs[2], line)
        self.assertNotIn(probs[3], line)
        self.assertIn("(+5 more, 8 in all", line)
        self.assertFalse(r.get("no_verdict"))
        self.assertIn("no captured step at width 1, context 20480", r["boundary"]["hollow"]["incomplete"])
        self.assertLessEqual(len(r["boundary"]["hollow"]["incomplete"]), 800)
        self.assertEqual(r["boundary"]["census"], {"exit": 0, "out": "census_out"})
        self.assertEqual(r["boundary"]["warnings"], ["w0"])
        self.assertIn("the hollow leg gave no verdict", " ".join(r["warnings"]))
        # three or fewer: no count; a normal hollow FAIL: no warning; a passing gate stays a pass
        r, _ = self.run_gpu({"correctness": "PASS"}, dict(g, problems=probs[:2]))
        self.assertNotIn("more", r["problems"][0])
        ok = {"ok": True, "launches_per_layer": 1, "checks": {"hollow": {"correctness": "FAIL", "log": "h"}}}
        r, _ = self.run_gpu({"correctness": "PASS"}, ok)
        self.assertEqual((r["problems"], r["warnings"]), ([], []))

    def test_no_verdict(self):
        r, _ = self.run_gpu({"correctness": None, "no_verdict": True, "incomplete": "lock"}, {"ok": True, "launches_per_layer": 1})
        self.assertTrue(r["no_verdict"])
        self.assertTrue(r["problems"][0].startswith("no_verdict: gpu fallback"), r["problems"])
        for g in ({"ok": False, "no_verdict": True, "problems": ["no_verdict: census: GPU lock busy"]},
                  {"ok": False, "problems": ["no_verdict: probe: ipc fault"]}):
            with self.subTest(gate=g):
                r, _ = self.run_gpu({"correctness": "PASS"}, g)
                self.assertTrue(r.get("no_verdict"))
                self.assertEqual(len(r["problems"]), 1)
                self.assertTrue(r["problems"][0].startswith("no_verdict: gpu boundary"), r["problems"])
        r, _ = self.run_gpu({"correctness": "PASS"}, {"ok": False, "problems": ["census: launches native kernels"]})
        self.assertFalse(r.get("no_verdict"))

    def test_check_reports_a_gpu_no_verdict_at_the_top(self):
        orig = HB.gpu_check

        def fake(*a, **k):
            return orig(*a, run=lambda d, log: {"correctness": None, "no_verdict": True, "incomplete": "lock", "log": log},
                        gate=lambda d, out: {"ok": True, "launches_per_layer": 1}, **k)
        with mock.patch.object(HB, "gpu_check", fake):
            c = HB.check(self.out, self.task, gpu=True, work=self.work)
        self.assertFalse(c["ok"])
        self.assertTrue(c["no_verdict"])
        self.assertTrue(any(p.startswith("no_verdict:") for p in c["problems"]), c["problems"])

    def test_no_gpu_lock_is_a_problem_not_a_crash(self):
        with mock.patch.dict(os.environ, {"GPU_LOCK": "", "GPU_POOL": ""}):
            c = HB.check(self.out, self.task, gpu=True, work=self.work)
        self.assertFalse(c["ok"])
        self.assertIn("no GPU lock", " ".join(c["problems"]))
        self.assertIn("lhbnc", c)                     # the CPU results are kept

    def test_out_of_range_width_beyond_the_frozen_ones(self):
        meta = dict(_r(os.path.join(self.task, "meta.json")), widths=[1, 2])
        (w, c), _ = HB.gpu_cases(meta, {"widths": [1, 2], "max_context": 2048})
        self.assertEqual((w, c), (3, [1024, 2048]))

    def test_fallback_runs_the_extreme_buckets(self):
        # a DSA index-K layer only has sequence checks above the indexer's top-k (2048): the fallback must reach the
        # largest supported bucket, not only the smallest
        meta = dict(_r(os.path.join(self.task, "meta.json")), widths=[1, 4], context_buckets=[1024, 8192])
        (w, c), (bw, bc) = HB.gpu_cases(meta, {"widths": [1, 4], "max_context": 8199})
        self.assertEqual((w, c), (5, [1024, 8192]))
        self.assertEqual((bw, bc), ([1, 4], [1024, 8192]))
        (w, c), _ = HB.gpu_cases(meta, {"widths": [1, 4], "max_context": 4096})
        self.assertEqual(c, [1024])               # buckets above max_context are never used


if __name__ == "__main__":
    unittest.main()
