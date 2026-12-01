"""N3b: framework_compat.py (the compat smoke of a candidate image) -- CPU parts with fakes."""

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)

import framework_compat as FC  # noqa: E402


@contextlib.contextmanager
def _fake_frameworks(mod):
    saved = sys.modules.get("frameworks")
    sys.modules["frameworks"] = mod
    try:
        yield
    finally:
        if saved is None:
            sys.modules.pop("frameworks", None)
        else:
            sys.modules["frameworks"] = saved


def _sgl_fake(removed):
    """A frameworks stand-in whose capture command always adds --disable-cuda-graph (the 8dabd1e6 behaviour) and a
    launcher that removed the flag (SGLang 1.0: the action calls parser.error) or still accepts it."""
    m = types.ModuleType("frameworks")

    class Removed(argparse.Action):
        def __call__(self, parser, ns, values, option_string=None):
            parser.error(f"{option_string} was removed")

    def parser():
        p = argparse.ArgumentParser(add_help=False)
        p.add_argument("--model-path")
        p.add_argument("--tp-size")
        if removed:
            p.add_argument("--disable-cuda-graph", nargs=0, action=Removed)
        else:
            p.add_argument("--disable-cuda-graph", action="store_true")
        return p

    m.sglang_serve_command = lambda model, tp, port, flags, n: (
        ["python3", "-m", "sglang.launch_server", "--model-path", model, "--tp-size", str(tp), "--disable-cuda-graph"]
        + list(flags))
    m.serve_cmd_flags = lambda cmd, name="vllm": cmd[cmd.index("--model-path") + 2:]

    def engine_kwargs(argv, model):
        p = parser()
        ns, unknown = p.parse_known_args(["--model-path", model] + list(argv))
        return {k: v for k, v in vars(ns).items() if v not in (None, False)}, unknown
    m.sglang_engine_kwargs = engine_kwargs
    return m


class CaptureCliTest(unittest.TestCase):
    def test_removed_flag_is_reported_not_raised(self):
        with _fake_frameworks(_sgl_fake(removed=True)):
            got = FC.capture_cli("sglang", ["--tp-size", "4"])
        self.assertFalse(got["ok"])
        self.assertIn("rejects the capture command", got["error"])
        self.assertIn("--disable-cuda-graph was removed", got["error"])

    def test_accepted_flag_is_eager(self):
        with _fake_frameworks(_sgl_fake(removed=False)):
            got = FC.capture_cli("sglang", [])
        self.assertTrue(got["ok"], got)
        self.assertTrue(got["eager"])


class PresetAndVerdictTest(unittest.TestCase):
    def test_read_preset(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "x.args")
            with open(p, "w") as fh:
                fh.write("--kind\nfull_moe\n--model\n/m\n--\n--tp\n4\n")
            init, deployed = FC.read_preset(p)
        self.assertEqual(init, ["--kind", "full_moe", "--model", "/m"])
        self.assertEqual(deployed, ["--tp", "4"])
        self.assertEqual(FC._preset_value(init, "--kind"), "full_moe")

    def test_smoke_runs_no_controls_and_no_static(self):
        import freeze_layer
        self.assertEqual(FC.SMOKE_STEPS, freeze_layer.STEPS[:freeze_layer.STEPS.index("smoke") + 1])
        self.assertNotIn("controls", FC.SMOKE_STEPS)
        self.assertNotIn("static", FC.SMOKE_STEPS)

    def test_verdict_order_and_first_error(self):
        rep = {"inventory": {"ok": False, "missing": ["vllm.x:y (no 'y')"], "imports_missing": []},
               "capture_cli": {"ok": True},
               "tests": {"ok": True},
               "smoke": {"ok": False, "error": "capture: boom"},
               "alignment": {"aligned": 1, "total": 2, "tables": [{"table": "a", "aligned": True},
                                                                 {"table": "b", "aligned": False}]}}
        v, first = FC.verdict(rep)
        self.assertEqual(v, ["names missing", "smoke failed", "tables misaligned"])
        self.assertEqual(first, "vllm.x:y (no 'y')")
        ok = {"inventory": {"ok": True}, "capture_cli": {"ok": True}, "tests": {"ok": True},
              "alignment": {"aligned": 2, "total": 2, "tables": []}}
        self.assertEqual(FC.verdict(ok), (["ok"], None))
        only = dict(ok, alignment={"aligned": 0, "total": 1, "tables": [{"table": "t", "aligned": False}]})
        v, first = FC.verdict(only)
        self.assertEqual(v, ["tables misaligned"])
        self.assertIn("1 of 1 tables: t", first)

    def test_alignment_error_is_not_ok(self):
        """A table check that raised (broken table, older tree) is a finding, never an ``ok`` by omission."""
        rep = {"inventory": {"ok": True, "declared": 3, "missing": [], "imports_missing": [],
                             "imports_missing_guarded": [], "undeclared_imports": ["f.py:3 vllm.a:b"]},
               "capture_cli": {"ok": True}, "tests": {"ok": True},
               "alignment_error": "AttributeError: module 'backend_table' has no attribute 'alignment'"}
        v, first = FC.verdict(rep)
        self.assertEqual(v, ["alignment check failed"])
        self.assertIn("has no attribute 'alignment'", first)
        rep.update(verdict=v, first_error=first)
        txt = FC.text_verdict(rep)
        self.assertIn("tables aligned: CHECK FAILED (AttributeError", txt)
        self.assertIn("1 unguarded imports undeclared", txt)
        self.assertIn("UNDECLARED f.py:3 vllm.a:b", txt)
        many = dict(rep, inventory=dict(rep["inventory"], undeclared_imports=[f"f.py:{i} vllm.a:b{i}" for i in range(13)]))
        txt = FC.text_verdict(many)
        self.assertEqual(txt.count("UNDECLARED f.py:"), FC.UNDECLARED_SHOWN)
        self.assertIn("... 3 more undeclared", txt)
        # another finding keeps its first error; the failed check is still listed
        rep2 = dict(rep, capture_cli={"ok": False, "error": "rejected"})
        self.assertEqual(FC.verdict(rep2), (["capture command rejected", "alignment check failed"], "rejected"))

    def test_failed_lines(self):
        lines = ["FAILED kernel_workflow/layer/tests/test_a.py::C::t - boom",
                 "SUBFAILED(table='x', op='y') kernel_workflow/layer/tests/test_b.py::K::s",
                 "ERROR tests/test_c.py::u", "PASSED x"]
        got = sorted(FC.norm_id(m.group(1)) for m in map(FC._FAILED_RE.match, lines) if m)
        self.assertEqual(got, ["test_a.py::C::t", "test_b.py::K::s", "test_c.py::u"])

    def test_summary_line_is_found_before_trailing_warnings(self):
        import subprocess
        from unittest import mock
        out = ("FAILED tests/test_a.py::t - x\n2 failed, 10 passed, 3 skipped, 4 subtests passed in 1.0s\n"
               "<sys>:0: DeprecationWarning: builtin type swigvarlink has no __module__ attribute\n")
        done = subprocess.CompletedProcess([], 1, stdout=out, stderr="")
        with tempfile.TemporaryDirectory() as td, mock.patch.object(FC.subprocess, "run", return_value=done):
            got = FC.run_tests(os.path.join(td, "layer", "tests"), os.path.join(td, "log"), known=["test_a.py::t"])
        self.assertEqual(got["counts"], {"failed": 2, "passed": 10, "skipped": 3, "subtests_passed": 4})
        self.assertEqual(got["known_failed"], ["test_a.py::t"])
        self.assertEqual(got["new_failed"], [])
        self.assertTrue(got["ok"])

    def test_timing_only(self):
        t = ("case w1_ctx1024: timing contended: stub speedup 1.97 outside (0.9, 1.1) with interference on the GPUs / "
             "host (pair ratios [4.1, 2.1]; rerun --from smoke when the box is quieter)")
        n = "case w1_ctx20480: stub speedup 1.3 outside (0.9, 1.1) (noisy GPU? rerun --from smoke)"
        self.assertTrue(FC.timing_only(f"{t}; {n}; see /x/smoke_full_moe.out\n$ bash gpu_lock.sh"))
        self.assertTrue(FC.timing_only(t))
        self.assertFalse(FC.timing_only(f"no 'CORRECTNESS: PASS'; {t}"))
        self.assertFalse(FC.timing_only(f"{t}; GEAK_TIMING_RECEIPT missing or all_primed is not true"))
        self.assertFalse(FC.timing_only(f"{n}; BASELINE_NOISE max_rel_err 0.2 is not well below tol 0.4: x"))
        self.assertFalse(FC.timing_only(""))

    def test_norm_id(self):
        self.assertEqual(FC.norm_id("kernel_workflow/layer/tests/test_a.py::C::t"), "test_a.py::C::t")
        self.assertEqual(FC.norm_id("test_a.py::t"), "test_a.py::t")


_REPO = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
_PREFLIGHT = os.path.join(_REPO, "e2e_workflow", "knowledge", "preflight.md")
_E2E_JS = os.path.join(_REPO, "e2e_workflow", "e2e_workflow.js")

_PROBES_ALL = {b: (True, f"probe {b} ok") for b in FC.OPTIONAL_BACKENDS + ("rocprofv3",)}
_IDENT = {"gfx": "gfx942", "target": "unknown", "marketing_name": "AMD Instinct MI300X", "physical_cu_count": 304,
          "visible_gpu_agents": 8}


def _fake_rep(verdict=("ok",), first=None, aligned=(28, 28)):
    """A framework_compat run (compat.json content) as main() builds it, without a framework."""
    tables = [{"table": f"t{i}", "aligned": i < aligned[0]} for i in range(aligned[1])]
    return {"framework": "vllm",
            "versions": {"framework": {"name": "vllm", "version": "0.34.1rc1.dev173+g5aea30579.rocm100",
                                       "commit": "5aea30579", "src_commit": "5aea30579ad6",
                                       "src_commit_source": "the installed wheel's +g hash",
                                       "image_digest": "sha256:52b79b6d"},
                         "packages": {"aiter": {"dist": "amd-aiter", "version": "0.1.29.post1", "commit": ""}},
                         "flydsl": "0.5.0", "hip": "7.2.53211", "python": "3.14.0"},
            "alignment": {"aligned": aligned[0], "total": aligned[1], "tables": tables},
            "inventory": {"ok": "names missing" not in verdict, "declared": 112, "modules": 36,
                          "missing": [] if "names missing" not in verdict else ["vllm.x:y (no 'y')"],
                          "imports_missing": [], "imports_missing_guarded": [], "undeclared_imports": [],
                          "probes": [{"module": "vllm.v1.worker.gpu.attn_utils",
                                      "alternatives": ["get_kv_cache_layer_configs", "get_kv_cache_spec"],
                                      "chosen": "get_kv_cache_layer_configs", "index": 0, "optional": False}]},
            "capture_cli": {"ok": True, "eager": True, "command": ["vllm", "serve"], "deployed_from": "(none)"},
            "tests": {"ok": True, "counts": {"passed": 10}, "new_failed": [], "known_failed": [],
                      "summary": "10 passed in 1s", "log": "/x/pytest.log"},
            "verdict": list(verdict), "first_error": first}


class EnvReportTest(unittest.TestCase):
    """U3.3: env_report.json has the e2e preflight's field names / types plus this check's fields."""

    def test_fake_ok_run_is_schema_valid_and_ok(self):
        doc = FC.env_report(_fake_rep(), _PROBES_ALL, _IDENT, ("/models/m", "DeepseekV4ForCausalLM", "bfloat16"),
                            "4+5+6+7", "/out/compat.json")
        self.assertEqual(FC.env_report_problems(doc), [])
        self.assertEqual(doc["verdict"], "ok")
        self.assertEqual((doc["backend"], doc["backend_version"], doc["framework_version"]),
                         ("vllm", "0.34.1rc1.dev173+g5aea30579.rocm100", "0.34.1rc1.dev173+g5aea30579.rocm100"))
        self.assertEqual(doc["rocm_version"], "7.2")
        # e2e value domains: arch class is the Director's category (unknown here), dtype the short form
        self.assertEqual((doc["model_arch_class"], doc["model_dtype"], doc["model_architecture"]),
                         ("unknown", "bf16", "DeepseekV4ForCausalLM"))
        self.assertEqual((doc["gfx"], doc["device_target"], doc["physical_cu_count"]), ("gfx942", "unknown", 304))
        self.assertEqual(doc["gpu_ids"], ["4", "5", "6", "7"])
        self.assertEqual(doc["trace_sources"], ["torch", "rocprofv3"])
        self.assertEqual(doc["available_backends"], list(FC.OPTIONAL_BACKENDS))
        self.assertEqual(doc["absent_backends"], {})
        self.assertEqual(doc["blockers"], [])
        # this check's own fields
        self.assertEqual(doc["schema"], FC.ENV_REPORT_SCHEMA)
        self.assertEqual(doc["alignment"], {"aligned": 28, "total": 28, "misaligned": []})
        self.assertEqual(doc["reads"]["probes"][0]["chosen"], "get_kv_cache_layer_configs")
        self.assertEqual(doc["cpu_tests"]["counts"], {"passed": 10})
        self.assertEqual(doc["compat_verdict"], ["ok"])
        self.assertEqual(doc["smoke"], {})
        json.dumps(doc)       # plain JSON

    def test_misaligned_tables_degrade_names_missing_block(self):
        doc = FC.env_report(_fake_rep(("tables misaligned",), "28 of 28 tables: t0", (0, 28)), _PROBES_ALL, _IDENT)
        self.assertEqual(FC.env_report_problems(doc), [])
        self.assertEqual(doc["verdict"], "degrade")
        self.assertTrue(any("28 of 28 backend tables misaligned" in x for x in doc["limitations"]))
        self.assertEqual(len(doc["alignment"]["misaligned"]), 28)
        doc = FC.env_report(_fake_rep(("names missing", "tables misaligned"), "vllm.x:y (no 'y')", (0, 28)),
                            _PROBES_ALL, _IDENT)
        self.assertEqual(FC.env_report_problems(doc), [])
        self.assertEqual(doc["verdict"], "block")
        self.assertEqual([b["check"] for b in doc["blockers"]], ["names missing"])
        self.assertEqual(doc["blockers"][0]["error"], "vllm.x:y (no 'y')")
        self.assertIn("capability-probed shim", doc["blockers"][0]["remedy"])
        self.assertEqual(doc["first_error"], "vllm.x:y (no 'y')")

    def test_unknown_device_and_absent_backends(self):
        probes = dict(_PROBES_ALL, flydsl=(False, "import aiter.ops.flydsl -> ModuleNotFoundError: x"),
                      rocprofv3=(False, "command -v rocprofv3 -> not found"))
        rep = _fake_rep()
        rep["versions"]["flydsl"] = None
        doc = FC.env_report(rep, probes, {"error": "rocminfo reported no non-gfx000 GPU agent"})
        self.assertEqual(FC.env_report_problems(doc), [])
        self.assertEqual((doc["gfx"], doc["device_target"], doc["device_name"]), ("unknown", "unknown", "unknown"))
        self.assertNotIn("physical_cu_count", doc)       # never guessed
        self.assertEqual(doc["trace_sources"], ["torch"])
        self.assertNotIn("flydsl", doc["available_backends"])
        self.assertEqual(sorted(doc["absent_backends"]["flydsl"]), ["mandated_by", "probe", "remedy"])
        self.assertIn("BOTH", doc["absent_backends"]["flydsl"]["remedy"])
        self.assertEqual(doc["verdict"], "degrade")
        self.assertTrue(any("top-level flydsl" in x for x in doc["limitations"]))

    def test_model_dtype_uses_the_e2e_short_form(self):
        for raw, want in (("bfloat16", "bf16"), ("torch.float16", "fp16"), ("float32", "fp32"),
                          ("float8_e4m3fn", "fp8"), ("", "unknown"), ("unknown", "unknown"), ("int4", "unknown")):
            self.assertEqual(FC.e2e_dtype(raw), want, raw)
        doc = FC.env_report(_fake_rep(), _PROBES_ALL, _IDENT)
        self.assertEqual((doc["model"], doc["model_arch_class"], doc["model_dtype"], doc["model_architecture"]),
                         ("", "unknown", "unknown", "unknown"))

    def test_schema_check_catches_wrong_types(self):
        doc = FC.env_report(_fake_rep(), _PROBES_ALL, _IDENT)
        bad = dict(doc, physical_cu_count="304", gpu_ids="0", verdict="pass", absent_backends={"ck": "no"})
        bad.pop("backend")
        got = FC.env_report_problems(bad)
        for want in ("missing backend", "physical_cu_count", "gpu_ids", "verdict 'pass'", "absent_backends.ck"):
            self.assertTrue(any(want in g for g in got), (want, got))
        self.assertTrue(FC.env_report_problems(dict(doc, verdict="block", blockers=[])))

    def test_field_names_are_the_e2e_preflight_names(self):
        """Every e2e field written is a field of the e2e preflight env_report example (preflight.md "Output") or of
        the e2e Setup schema (framework_version / rocm_version), with the example's JSON type."""
        import re
        if not (os.path.isfile(_PREFLIGHT) and os.path.isfile(_E2E_JS)):
            self.skipTest("no e2e_workflow in this tree")
        with open(_PREFLIGHT) as fh:
            text = fh.read()
        block = text[text.index("## Output"):]
        block = block[block.index("```json") + len("```json"):]
        block = block[:block.index("```")]
        block = re.sub(r"//[^\n]*", "", block)
        block = re.sub(r",\s*}", "}", block)
        example = json.loads(block)
        with open(_E2E_JS) as fh:
            js = fh.read()
        setup = js[js.index("const SETUP_SCHEMA"):]
        setup = setup[:setup.index("]);")]
        setup_names = set(re.findall(r"(\w+): \{ type: '(\w+)'", setup))
        for k, typ in FC.E2E_FIELDS.items():
            if k in example:
                want = {str: str, int: int, list: list, dict: dict}[typ]
                self.assertIsInstance(example[k], want, k)
            else:
                self.assertIn((k, {str: "string", int: "number"}[typ]), setup_names, k)
        self.assertEqual(set(FC.E2E_FIELDS) - set(example), {"framework_version", "rocm_version"})
        self.assertIn("ok|degrade|block", example["verdict"])
        self.assertEqual(set(FC.OPTIONAL_BACKENDS) - {"ck"}, set(example["available_backends"]))


class MainTest(unittest.TestCase):
    def test_framework_not_installed(self):
        import importlib.util
        from unittest import mock
        if importlib.util.find_spec("sglang") is not None:
            self.skipTest("sglang is installed here")
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()) as out, \
                mock.patch.object(FC, "device_identity", return_value={"error": "no GPU agent"}), \
                mock.patch.object(FC, "probe_backends", return_value={}):
            rc = FC.main(["--framework", "sglang", "--out", td, "--no-tests"])
            with open(os.path.join(td, "compat.json")) as fh:
                rep = json.load(fh)
            with open(os.path.join(td, "env_report.json")) as fh:
                env = json.load(fh)
        self.assertEqual(rc, 1)
        self.assertEqual(rep["verdict"], ["names missing"])
        self.assertIn("not installed", rep["first_error"])
        self.assertIn("FRAMEWORK_COMPAT: names missing", out.getvalue())
        # always written, even on block (preflight.md "Output (always write, even on block)")
        self.assertEqual(FC.env_report_problems(env), [])
        self.assertEqual((env["backend"], env["backend_version"], env["verdict"]), ("sglang", "", "block"))
        self.assertIn("not installed", env["blockers"][0]["error"])
        self.assertEqual(rep["env_report"], os.path.join(td, "env_report.json"))


if __name__ == "__main__":
    unittest.main()
