"""CPU tests of the UT-lite hooks in the workflow scripts (U4): vendoring / pins, verify_freeze's lite static
checks, contract_stage.Session's live-reference source, the oracle fingerprint, fuse workspace links."""

import json
import os
import shutil
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, _HERE)

import frameworks as FW  # noqa: E402
import task_scaffold as TS  # noqa: E402
import verify_freeze as VF  # noqa: E402

try:
    import torch
    HAVE_TORCH = True
except Exception:  # noqa: BLE001
    HAVE_TORCH = False

from test_synth_ref import _lite_task  # noqa: E402


class VendorPinTest(unittest.TestCase):
    def test_lite_files_include_the_generator(self):
        self.assertIn("synth_ref.py", FW.lite_files({"ut_mode": "lite", "input_source": "prefix"}))

    def test_pin_lite_pins_manifest_and_facts(self):
        saved = list(sys.path)       # task_scaffold.pin + importing mp_harness pop sys.path[0] (existing behaviour)
        self.addCleanup(lambda: sys.path.__setitem__(slice(None), saved))
        with tempfile.TemporaryDirectory() as d:
            t = os.path.join(d, "lite")
            TS.vendor(t, runtime=False, ut_mode="lite", input_source="prefix")
            os.makedirs(os.path.join(t, "facts"))
            json.dump({"a": 1}, open(os.path.join(t, "facts", "kv.json"), "w"))
            json.dump({"schema": "mk.ut_manifest/1"}, open(os.path.join(t, "ut_manifest.json"), "w"))
            open(os.path.join(t, "cases.py"), "w").write("")
            json.dump({"ut_mode": "lite", "input_source": "prefix"}, open(os.path.join(t, "meta.json"), "w"))
            pins = TS.pin(t)
            self.assertIn("ut_manifest.json", pins)
            self.assertIn("facts", pins)
            self.assertIn("synth_ref.py", pins)

    def test_verify_canonical_and_required_pins(self):
        lite = {"ut_mode": "lite", "input_source": "prefix"}
        self.assertIn("synth_ref.py", VF.canonical(lite))
        self.assertTrue({"ut_manifest.json", "facts", "synth_ref.py"} <= set(VF.required_pins(lite)))


class LiteStaticTest(unittest.TestCase):
    def _task(self, d):
        import prefix_live as PL
        import prune_checkpoint as PC
        import ut_manifest as UM
        t, meta = _lite_task(os.path.join(d, "task"))
        # the source checkpoint and its pruned cut (MK_PRUNE_CACHE), pinned by facts/checkpoint.json
        model = os.path.join(d, "M")
        os.makedirs(model)
        json.dump({"num_hidden_layers": 4}, open(os.path.join(model, "config.json"), "w"))
        json.dump({"weight_map": {"model.layers.3.w": "a.safetensors"}}, open(os.path.join(model, PC.INDEX), "w"))
        old = os.environ.get(PL.PRUNE_CACHE_ENV)
        os.environ[PL.PRUNE_CACHE_ENV] = os.path.join(d, "prune")
        self.addCleanup(lambda: os.environ.pop(PL.PRUNE_CACHE_ENV) if old is None
                        else os.environ.__setitem__(PL.PRUNE_CACHE_ENV, old))
        meta.update(widths=[1], context_buckets=[64, 256], tp=2, model_path=model)
        json.dump(meta, open(os.path.join(t, "meta.json"), "w"))
        k = PC.keep_for_layer({"num_hidden_layers": 4}, 3)
        out = os.path.join(d, "prune", f"M_L{k}_{PC.cache_key(model, k, False)}")
        os.makedirs(out)
        for f in ("config.json", PC.INDEX):
            shutil.copy(os.path.join(model, f), os.path.join(out, f))
        open(os.path.join(out, "a.safetensors"), "wb").write(b"x" * 10)
        json.dump({}, open(os.path.join(out, ".prune_done.json"), "w"))
        F = os.path.join(t, "facts")
        json.dump(PL.checkpoint_facts(meta, out, k), open(os.path.join(F, "checkpoint.json"), "w"))
        os.makedirs(os.path.join(t, "reference_io"))
        for name in ("capture_summary", "steps"):
            json.dump({"steps": [{}]} if name == "steps" else {}, open(os.path.join(F, f"{name}.json"), "w"))
        json.dump({"runs": [{"ctx": 64, "width": 1, "steps": 5}, {"ctx": 256, "width": 1, "steps": 5}]},
                  open(os.path.join(F, "workload.json"), "w"))
        json.dump(UM.generate_prefix(t, steps=5), open(os.path.join(t, "ut_manifest.json"), "w"))
        return t, meta

    def test_clean_lite_task_passes(self):
        with tempfile.TemporaryDirectory() as d:
            t, meta = self._task(d)
            rep = VF.Report()
            VF.check_lite_static(t, meta, rep)
            self.assertEqual(rep.errors, [])
            self.assertEqual(rep.info["ut_lite"]["manifest_cases"], ["w1_ctx64", "w1_ctx256"])
            self.assertTrue(rep.info["checkpoint"]["verified_sha256"])

    def test_activation_dump_and_missing_bucket_refused(self):
        with tempfile.TemporaryDirectory() as d:
            t, meta = self._task(d)
            open(os.path.join(t, "reference_io", "rank0.pt"), "w").write("x")
            meta["context_buckets"] = [64, 256, 4096]
            rep = VF.Report()
            VF.check_lite_static(t, meta, rep)
            self.assertTrue(any("activation dump" in e for e in rep.errors))
            self.assertTrue(any("4096" in e for e in rep.errors))

    def test_no_kv_refused_when_facts_have_caches(self):
        with tempfile.TemporaryDirectory() as d:
            t, meta = self._task(d)
            rep = VF.Report()
            VF.check_lite_static(t, meta, rep, need_kv=False)
            self.assertTrue(any("--no-kv" in e for e in rep.errors))

    def test_multi_cache_task_from_facts(self):
        with tempfile.TemporaryDirectory() as d:
            t, _ = self._task(d)
            self.assertFalse(VF.multi_cache_task(t))
            kv = json.load(open(os.path.join(t, "facts", "kv.json")))
            kv["caches"][0]["registered_by_prefix"] = True
            json.dump(kv, open(os.path.join(t, "facts", "kv.json"), "w"))
            self.assertTrue(VF.multi_cache_task(t))


@unittest.skipUnless(HAVE_TORCH, "torch")
class SessionTest(unittest.TestCase):
    def test_session_reads_the_live_cache_or_names_the_command(self):
        import contract_stage as CS
        import synth_ref as SR
        with tempfile.TemporaryDirectory() as d:
            t, meta = _lite_task(d)
            S = CS.Session(t)
            with self.assertRaises(RuntimeError) as cm:
                S.io(0)
            self.assertIn("synth_ref.py build", str(cm.exception))
            ref = {"layer": "m:L", "layer_index": 3, "boundaries": ["mlp"], "skipped": {}, "framework": {},
                   "steps": [{"args": [torch.ones(1)], "kwargs": {}, "boundaries": {"mlp": []}, "out": torch.ones(1, 2),
                              "extra": {}}]}
            SR.save(t, 1, ref, meta)
            S = CS.Session(t)
            self.assertEqual(S.n_steps if False else len(S.io(1)["steps"]), 1)
            self.assertTrue(S.is_captured(1, S.step(1, 0)["out"]))

    def test_oracle_fingerprint_follows_the_lite_inputs(self):
        import freeze_layer as FL
        with tempfile.TemporaryDirectory() as d:
            t, _ = _lite_task(d)
            a = FL.oracle_fingerprint(t)
            with open(os.path.join(t, "ut_manifest.json"), "a") as fh:
                fh.write(" ")
            b = FL.oracle_fingerprint(t)
            with open(os.path.join(t, "facts", "kv.json"), "a") as fh:
                fh.write(" ")
            self.assertNotEqual(a, b)
            self.assertNotEqual(b, FL.oracle_fingerprint(t))


class FuseLinkTest(unittest.TestCase):
    def test_cache_is_linked_like_the_dumps(self):
        import fuse_gate as FG
        self.assertIn("cache", FG.OPTIONAL_LINKED)
        with tempfile.TemporaryDirectory() as d:
            src, dst = os.path.join(d, "task"), os.path.join(d, "ws")
            for sub in ("layer_weights", "cache"):
                os.makedirs(os.path.join(src, sub))
            open(os.path.join(src, "meta.json"), "w").write("{}")
            FG.copy_ws(src, dst)
            self.assertTrue(os.path.islink(os.path.join(dst, "cache")))
            self.assertFalse(os.path.exists(os.path.join(dst, "reference_io")))   # absent in the task: not linked
            shutil.rmtree(dst)


if __name__ == "__main__":
    unittest.main()
