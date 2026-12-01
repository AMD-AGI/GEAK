"""CPU tests of SGLang prefix-live (ut-lite-sgl Part B, U11): prefix_live_sglang.py's framework-free parts and the
Freeze-side wiring (frameworks.lite_files, task_scaffold vendoring, the manifest's SGLang identity, freeze_layer init,
cases_sglang's lite refusals, the deterministic prefix-MoE wrapper with a fake aiter runner). The GPU path is
exercised by $SS/s1, $SS/s2 and the SGLang prefix Freeze / A/B (<dev>/ut_lite_sgl/patches/S*.md)."""

import collections
import contextlib
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None

import frameworks as FW  # noqa: E402
import prefix_live_sglang as PLS  # noqa: E402
import task_scaffold as TS  # noqa: E402

MIMO_LIKE = {"num_hidden_layers": 8, "hybrid_layer_pattern": [0, 1, 1, 1, 1, 0, 1, 1],
             "moe_layer_freq": [0, 1, 1, 1, 1, 1, 1, 1]}


class CheckpointCutTest(unittest.TestCase):
    def test_keep_layers_keeps_the_successor(self):
        import prune_checkpoint as PC
        for L in range(0, 6):
            k = PLS.keep_layers(MIMO_LIKE, L)
            self.assertGreaterEqual(k, L + 2)
            self.assertGreaterEqual(k, PC.keep_for_layer(MIMO_LIKE, L))
        self.assertEqual(PLS.keep_layers({"num_hidden_layers": 48}, 5), 7)

    def test_pruned_model_resolve_only(self):
        with tempfile.TemporaryDirectory() as d:
            model = os.path.join(d, "M")
            os.makedirs(model)
            json.dump(MIMO_LIKE, open(os.path.join(model, "config.json"), "w"))
            json.dump({"weight_map": {}}, open(os.path.join(model, "model.safetensors.index.json"), "w"))
            old = os.environ.get("MK_PRUNE_CACHE")
            os.environ["MK_PRUNE_CACHE"] = os.path.join(d, "cache")
            try:
                with self.assertRaises(PLS.PrefixError) as cm:
                    PLS.pruned_model({"model_path": model, "representative_index": 5}, build=False)
                self.assertIn("_L7_", str(cm.exception))         # K = L + 2 for SGLang (the vLLM cut is 6)
                self.assertIn("prefix_live_sglang.py checkpoint", str(cm.exception))
            finally:
                if old is None:
                    os.environ.pop("MK_PRUNE_CACHE", None)
                else:
                    os.environ["MK_PRUNE_CACHE"] = old


class IdentityTest(unittest.TestCase):
    def test_identity_names_version_mode_and_files(self):
        idn = PLS.identity(_SCRIPTS)
        self.assertEqual((idn["script"], idn["version"], idn["prefix_moe"]),
                         ("prefix_live_sglang.py", PLS.VERSION, PLS.PREFIX_MOE_DEFAULT))
        self.assertEqual(sorted(idn["files"]), sorted(PLS.IDENTITY_FILES))

    def test_identity_problems(self):
        with tempfile.TemporaryDirectory() as t:
            for f in PLS.IDENTITY_FILES:
                shutil.copy2(os.path.join(_SCRIPTS, f), os.path.join(t, f))
            man = {"generator": {"sglang": PLS.identity(t)}}
            self.assertEqual(PLS.identity_problems(t, man), [])
            self.assertIn("missing", PLS.identity_problems(t, {"generator": {}})[0])
            with open(os.path.join(t, "cases_sglang.py"), "a") as fh:
                fh.write("\n# edited\n")
            self.assertEqual(PLS.identity_problems(t, man),
                             ["manifest generator.sglang.files[cases_sglang.py] does not match the vendored cases_sglang.py"])
            bad = {"generator": {"sglang": dict(PLS.identity(t), version="0", prefix_moe="x")}}
            p = PLS.identity_problems(t, bad)
            self.assertTrue(any("version" in x for x in p) and any("prefix_moe" in x for x in p), p)


class PrefillFieldTest(unittest.TestCase):
    """W7: generator.sglang.prefix_moe_prefill -- recorded by identity() for a new Freeze, absent (= the pre-W7 path)
    in every older manifest, validated by identity_problems / prefill_mode."""

    def _vendor(self, t, legacy=False):
        for f in PLS.IDENTITY_FILES:
            shutil.copy2(os.path.join(_SCRIPTS, f), os.path.join(t, f))
        if legacy:      # a generator file from before the field (does not mention it)
            src = open(os.path.join(t, PLS.SCRIPT)).read().replace(PLS._PREFILL_MARK, "PREFIX_MOE_X_MODES")
            open(os.path.join(t, PLS.SCRIPT), "w").write(src)

    def test_identity_records_the_new_mode_only_for_a_file_that_reads_it(self):
        self.assertEqual(PLS.identity(_SCRIPTS)["prefix_moe_prefill"], "two_stage")
        self.assertEqual(PLS.PREFIX_MOE_PREFILL_NEW, "two_stage")
        with tempfile.TemporaryDirectory() as t:
            self._vendor(t, legacy=True)
            idn = PLS.identity(t)
            self.assertNotIn("prefix_moe_prefill", idn)
            self.assertEqual(sorted(idn), ["files", "prefix_moe", "script", "version"])   # the pre-W7 keys

    def test_prefill_mode_absent_is_legacy(self):
        self.assertEqual(PLS.PREFIX_MOE_PREFILL_LEGACY, "aiter_default")
        for man in ({}, {"generator": {}}, {"generator": {"sglang": {"prefix_moe": "topk_split"}}},
                    {"generator": {"sglang": {"prefix_moe": "native"}}}):
            self.assertEqual(PLS.prefill_mode(man), "aiter_default")
        self.assertEqual(PLS.prefill_mode({"generator": {"sglang": {"prefix_moe_prefill": "two_stage"}}}),
                         "two_stage")
        with self.assertRaises(PLS.PrefixError):
            PLS.prefill_mode({"generator": {"sglang": {"prefix_moe_prefill": "bogus"}}})
        with self.assertRaises(PLS.PrefixError):      # two_stage applies to the topk_split calls only
            PLS.prefill_mode({"generator": {"sglang": {"prefix_moe": "native", "prefix_moe_prefill": "two_stage"}}})

    def test_identity_problems_of_the_field(self):
        with tempfile.TemporaryDirectory() as t:
            self._vendor(t)
            man = {"generator": {"sglang": PLS.identity(t)}}
            self.assertEqual(PLS.identity_problems(t, man), [])
            bad = {"generator": {"sglang": dict(PLS.identity(t), prefix_moe_prefill="x")}}
            self.assertTrue(any("prefix_moe_prefill" in x for x in PLS.identity_problems(t, bad)))
            old = {"generator": {"sglang": {k: v for k, v in PLS.identity(t).items() if k != "prefix_moe_prefill"}}}
            self.assertEqual(PLS.identity_problems(t, old), [])                     # an old manifest stays valid
        with tempfile.TemporaryDirectory() as t:
            self._vendor(t, legacy=True)
            claim = {"generator": {"sglang": dict(PLS.identity(t), prefix_moe_prefill="two_stage")}}
            self.assertTrue(any("does not read it" in x for x in PLS.identity_problems(t, claim)))

    def test_old_manifest_without_the_field_keeps_its_bytes(self):
        """A manifest written before W7 has no prefix_moe_prefill; nothing rewrites or re-derives it (the reference cache
        key hashes the manifest file), and the generator reads it as the pre-W7 path."""
        import ut_manifest as UM
        with tempfile.TemporaryDirectory() as d:
            json.dump({"context_buckets": [1024], "widths": [1], "tp": 4, "framework": {"name": "sglang"}},
                      open(os.path.join(d, "meta.json"), "w"))
            json.dump({"steps": 8}, open(os.path.join(d, "freeze_spec.json"), "w"))
            self._vendor(d, legacy=True)
            man = UM.generate_prefix(d)
            self.assertNotIn("prefix_moe_prefill", man["generator"]["sglang"])     # legacy vendored generator
            self.assertEqual(PLS.prefill_mode(man), "aiter_default")
        with tempfile.TemporaryDirectory() as d:
            self._task_new(d)
            self.assertEqual(UM.generate_prefix(d)["generator"]["sglang"]["prefix_moe_prefill"], "two_stage")

    def _task_new(self, d):
        json.dump({"context_buckets": [1024], "widths": [1], "tp": 4, "framework": {"name": "sglang"}},
                  open(os.path.join(d, "meta.json"), "w"))
        json.dump({"steps": 8}, open(os.path.join(d, "freeze_spec.json"), "w"))
        self._vendor(d)

    def test_vllm_manifest_unchanged(self):
        import ut_manifest as UM
        with tempfile.TemporaryDirectory() as d:
            json.dump({"context_buckets": [1024], "widths": [1], "tp": 4}, open(os.path.join(d, "meta.json"), "w"))
            json.dump({"steps": 8}, open(os.path.join(d, "freeze_spec.json"), "w"))
            self.assertNotIn("sglang", UM.generate_prefix(d)["generator"])


class TwoStageChoiceTest(unittest.TestCase):
    """two_stage_choice on a fake aiter.fused_moe: a 1-stage selection becomes the one-token selection; 2-stage
    selections pass through; a one-token 1-stage selection is refused; the module attribute is restored."""

    def _fm(self, one_token_1stage=False, one_token_ksplit=1):
        Md = collections.namedtuple("Md", "tag run_1stage ksplit")
        seen = []

        def get_2stage_cfgs(token, model_dim, *rest, **kw):
            seen.append(token)
            if token == 1:
                return Md("2stage@1", one_token_1stage, one_token_ksplit)
            return Md(f"1stage@{token}", token > 32, 0)
        return types.SimpleNamespace(get_2stage_cfgs=get_2stage_cfgs), seen

    def test_swap_and_restore(self):
        fm, seen = self._fm()
        orig = fm.get_2stage_cfgs
        stats = {}
        with PLS.two_stage_choice(fm, stats):
            self.assertEqual(fm.get_2stage_cfgs(1024, 4096, x=1).tag, "2stage@1")
            self.assertEqual(fm.get_2stage_cfgs(16, 4096).tag, "1stage@16")         # already 2-stage: as selected
            self.assertEqual(fm.get_2stage_cfgs(16384, 4096).tag, "2stage@1")
        self.assertIs(fm.get_2stage_cfgs, orig)
        self.assertEqual(stats, {"forced": 2, "buckets": [1024, 16384]})
        self.assertEqual(seen, [1024, 1, 16, 16384, 1])

    def test_refuses_without_a_two_stage_path(self):
        fm, _ = self._fm(one_token_1stage=True)
        with PLS.two_stage_choice(fm, {}), self.assertRaises(PLS.PrefixError):
            fm.get_2stage_cfgs(1024, 4096)

    def test_refuses_a_split_k_one_token_selection(self):
        # a tuned one-token row with ksplit > 1 (stage-1 split-K: order-dependent accumulation) is never substituted
        fm, _ = self._fm(one_token_ksplit=2)
        stats = {}
        with PLS.two_stage_choice(fm, stats):
            self.assertEqual(fm.get_2stage_cfgs(16, 4096).tag, "1stage@16")         # no substitution: untouched
            with self.assertRaises(PLS.PrefixError):
                fm.get_2stage_cfgs(1024, 4096)
        self.assertEqual(stats, {})
        for k in (0, 1):                                                              # 0 (aiter's "none") and 1 pass
            fm, _ = self._fm(one_token_ksplit=k)
            with PLS.two_stage_choice(fm, {}):
                self.assertEqual(fm.get_2stage_cfgs(1024, 4096).tag, "2stage@1")


class GenerateLegacyKeysTest(unittest.TestCase):
    """Generator.generate / generate_for with a fake worker: a manifest WITHOUT prefix_moe_prefill calls
    deterministic_moe(gen) with one argument and keeps the pre-W7 _prefix / facts key sets exactly; a two_stage one
    passes the mode and adds exactly prefix_moe_prefill / prefix_moe_forced."""

    LEGACY_PREFIX = {"timing", "tokens", "version", "chunk", "prefix_moe", "prefix_moe_calls", "canonicalised_layers"}
    LEGACY_INFO = {"rank", "framework", "generator", "version", "worker_s", "generate_s", "cases", "model_dir",
                   "keep_layers", "prefill_chunk", "canonicalised_layers", "prefix_moe", "prefix_moe_calls", "index",
                   "n_steps", "max_mem_gib"}
    NEW = {"prefix_moe_prefill", "prefix_moe_forced"}

    def _man(self, prefill):
        sg = {"prefix_moe": "topk_split"}
        if prefill is not None:
            sg["prefix_moe_prefill"] = prefill
        return {"generator": {"sglang": sg}, "kv": {"prefill_chunk": 1024},
                "layer_cases": [{"sig": "w1_ctx8", "width": 1, "ctx": 8, "steps": 2, "seeds": [3]}]}

    def _gen(self, calls):
        class Rec:
            def __init__(self, *a, **k):
                pass

            def payload(self):
                return {"steps": [{"extra": {}}, {"extra": {}}]}
        env = types.SimpleNamespace(lcs=types.SimpleNamespace(SglRecorder=Rec, kv_window_extra=lambda: None),
                                    layer=object(), index=5, lc=types.SimpleNamespace(summarize=lambda ref: {}),
                                    device="cpu", prefix_info={"worker_s": 1.0})
        g = PLS.Generator.__new__(PLS.Generator)
        g.env, g.L, g.moe_calls, g.moe_forced, g._iset_specs = env, 5, 0, None, {1: None}
        g.mr = types.SimpleNamespace(model_config=types.SimpleNamespace(hf_config=types.SimpleNamespace(vocab_size=10)))

        @contextlib.contextmanager
        def fake_dm(*args):
            calls.append(args)
            if len(args) > 1:
                args[0].moe_forced = {"forced": 4, "buckets": [1024]}
            yield
        g._cases = lambda *a, **k: None
        return g, fake_dm

    def _run(self, prefill):
        from unittest import mock
        calls = []
        g, fake_dm = self._gen(calls)
        meta = {"target_callable": "m:Layer.forward"}
        with mock.patch.object(PLS, "deterministic_moe", fake_dm), mock.patch.object(PLS, "server_chunk", lambda: 0):
            ref = g.generate(meta, self._man(prefill), log=lambda s: None)
        return g, calls, ref

    def test_legacy_manifest_keeps_the_pre_w7_call_and_keys(self):
        g, calls, ref = self._run(None)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(calls[0]), 1)                       # deterministic_moe(self): no stage hook argument
        self.assertIs(calls[0][0], g)
        self.assertEqual(set(ref["_prefix"]), self.LEGACY_PREFIX)

    def test_two_stage_manifest_adds_exactly_the_new_keys(self):
        g, calls, ref = self._run("two_stage")
        self.assertEqual(calls, [(g, "two_stage")])
        self.assertEqual(set(ref["_prefix"]), self.LEGACY_PREFIX | self.NEW)
        self.assertEqual(ref["_prefix"]["prefix_moe_prefill"], "two_stage")
        self.assertEqual(ref["_prefix"]["prefix_moe_forced"], {"forced": 4, "buckets": [1024]})

    @unittest.skipIf(torch is None, "torch not installed")
    def test_generate_for_facts_keys(self):
        from unittest import mock
        for prefill, want in ((None, self.LEGACY_INFO), ("two_stage", self.LEGACY_INFO | self.NEW)):
            calls = []
            g, fake_dm = self._gen(calls)
            written = {}
            sr = types.SimpleNamespace(manifest=lambda task: self._man(prefill), save=lambda *a: "/x")
            g.close = lambda: None
            with tempfile.TemporaryDirectory() as d, \
                    mock.patch.object(PLS, "deterministic_moe", fake_dm), \
                    mock.patch.object(PLS, "server_chunk", lambda: 0), \
                    mock.patch.object(PLS, "_load", lambda n: sr if n == "synth_ref" else PLS._MODS.get(n) or
                                      PLS.importlib.import_module(n)), \
                    mock.patch.object(PLS, "Generator", lambda env: g), \
                    mock.patch.object(PLS, "layer_payload", lambda lc, layer: ({}, {"nbytes": 0}, None)), \
                    mock.patch.object(PLS, "_write_json", lambda path, obj: written.__setitem__(path, obj)), \
                    mock.patch.object(torch.cuda, "max_memory_allocated", lambda *_a: 0), \
                    mock.patch.dict(os.environ, {PLS.FACTS_ENV: "1"}), \
                    contextlib.redirect_stdout(open(os.devnull, "w")):
                orig_gen = g.generate
                g.generate = lambda meta, man, **k: orig_gen(meta, man, log=lambda s: None, **k)
                _ref, info = PLS.generate_for(g.env, d, {"target_callable": "m:Layer.forward"}, 3)
                facts = [v for k, v in written.items() if k.endswith(os.path.join("facts", "prefix_rank3.json"))]
            self.assertEqual(set(info), want, prefill)
            self.assertEqual(len(facts), 1)
            self.assertEqual(set(facts[0]), want, prefill)


class VendoringTest(unittest.TestCase):
    def test_lite_files(self):
        sg = {"ut_mode": "lite", "input_source": "prefix", "framework": {"name": "sglang"}}
        self.assertEqual(FW.lite_files(sg), ("synth_ref.py", "prefix_live.py", "prune_checkpoint.py",
                                             "prefix_live_sglang.py"))
        # vLLM / framework-less metas and the mode-string form are unchanged
        self.assertEqual(FW.lite_files({"ut_mode": "lite", "input_source": "prefix"}),
                         ("synth_ref.py", "prefix_live.py", "prune_checkpoint.py"))
        self.assertEqual(FW.lite_files("lite", "prefix"), ("synth_ref.py", "prefix_live.py", "prune_checkpoint.py"))

    def test_vendor_and_pin_lists(self):
        self.assertIn("prefix_live_sglang.py", TS.PINNED)
        with tempfile.TemporaryDirectory() as d:
            TS.vendor(os.path.join(d, "s"), runtime=False, framework="sglang", ut_mode="lite", input_source="prefix")
            TS.vendor(os.path.join(d, "v"), runtime=False, framework="vllm", ut_mode="lite", input_source="prefix")
            self.assertTrue(os.path.isfile(os.path.join(d, "s", "prefix_live_sglang.py")))
            self.assertTrue(os.path.isfile(os.path.join(d, "s", "prefix_live.py")))
            self.assertFalse(os.path.exists(os.path.join(d, "v", "prefix_live_sglang.py")))


class ManifestTest(unittest.TestCase):
    def _task(self, d, fw):
        meta = {"context_buckets": [1024], "widths": [1], "tp": 4}
        if fw:
            meta["framework"] = {"name": fw}
        json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
        json.dump({"steps": 8}, open(os.path.join(d, "freeze_spec.json"), "w"))

    def test_sglang_manifest_names_its_generator(self):
        import ut_manifest as UM
        with tempfile.TemporaryDirectory() as d:
            self._task(d, "sglang")
            man = UM.generate_prefix(d)
            self.assertEqual(man["generator"]["sglang"], PLS.identity(_SCRIPTS))
            self.assertEqual(man["generator"]["script"], "prefix_live.py")        # unchanged keys
            for f in PLS.IDENTITY_FILES:                                         # vendored copies win
                shutil.copy2(os.path.join(_SCRIPTS, f), os.path.join(d, f))
            self.assertEqual(UM.generate_prefix(d)["generator"]["sglang"], PLS.identity(d))
        with tempfile.TemporaryDirectory() as d:
            self._task(d, None)
            self.assertNotIn("sglang", UM.generate_prefix(d)["generator"])      # a vLLM manifest is unchanged


class InitTest(unittest.TestCase):
    def _init(self, d, *extra):
        cmd = [sys.executable, os.path.join(_SCRIPTS, "freeze_layer.py"), "init", "--task", d, "--kind", "k",
               "--target", "m:L", "--index", "1", "--layer-indices", "1", "--model", d, "--tp", "4",
               "--tp-groups", "0+1+2+3", "--gpu-pool", "0", "--contexts", "1024", "--gpu-lock", "/bin/true",
               "--framework", "sglang"] + list(extra)
        # MK_FW_DETECT=off: this builds an SGLang task wherever the suite runs (a vLLM image would refuse it)
        return subprocess.run(cmd + ["--", "--x"], capture_output=True, text=True,
                              env=dict(os.environ, MK_FW_DETECT="off"))

    def test_sglang_lite_is_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._init(d, "--ut-mode", "lite")
            self.assertEqual(r.returncode, 0, r.stderr)
            s = json.load(open(os.path.join(d, "freeze_spec.json")))
            self.assertEqual((s["ut_mode"], s["input_source"], s["weights_source"], s["framework"]["name"]),
                             ("lite", "prefix", "checkpoint", "sglang"))

    def test_sglang_capture_lite_refused(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._init(d, "--ut-mode", "lite", "--input-source", "capture")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("--input-source prefix", r.stderr)
            self.assertFalse(os.path.exists(os.path.join(d, "freeze_spec.json")))


@unittest.skipIf(torch is None, "needs torch")
class CasesSglangLiteTest(unittest.TestCase):
    def test_capture_lite_refused_before_any_gpu_work(self):
        import cases_sglang as CS
        with tempfile.TemporaryDirectory() as t:
            json.dump({"ut_mode": "lite", "input_source": "capture", "representative_index": 1},
                      open(os.path.join(t, "meta.json"), "w"))
            json.dump({"input_source": "capture"}, open(os.path.join(t, "ut_manifest.json"), "w"))
            shutil.copy2(os.path.join(_SCRIPTS, "synth_ref.py"), os.path.join(t, "synth_ref.py"))
            with self.assertRaises(Exception) as cm:     # cases_sglang's or synth_ref's (LiteRefError) refusal
                CS.LayerEnv.build(t, {"ut_mode": "lite"}, 0, 4)
            self.assertIn(type(cm.exception).__name__, ("NotImplementedError", "LiteRefError"))
            self.assertIn("prefix", str(cm.exception))

    def test_dump_or_missing_ut_mode_refused_before_any_gpu_work(self):
        import cases_sglang as CS
        for mode in ("dump", None):
            with self.subTest(ut_mode=mode), tempfile.TemporaryDirectory() as t:
                m = {"input_source": "prefix", "representative_index": 1}
                if mode:
                    m["ut_mode"] = mode
                json.dump(m, open(os.path.join(t, "meta.json"), "w"))    # an old dump task: no synth_ref.py vendored
                with self.assertRaises(NotImplementedError) as cm:
                    CS.LayerEnv.build(t, dict(m), 0, 4)
                self.assertIn("development tree", str(cm.exception))
                self.assertIn(mode or "dump", str(cm.exception))

    def test_layer_payload_is_the_dump_format(self):
        import layer_capture_sglang as LCS

        class Lay(nn.Module):
            def __init__(self, config=None, layer_id=0, buf=None):
                super().__init__()
                self.lin = nn.Linear(4, 2)
                self.register_buffer("cos", torch.ones(3))
                self.buf = buf
        LCS.wrap_init_args(Lay)
        buf = torch.zeros(2, 2, dtype=torch.int32)
        lay = Lay(layer_id=3, buf=buf)
        p, index, ctor = PLS.layer_payload(LCS.lc, lay)
        self.assertEqual(sorted(p["params"]), ["lin.bias", "lin.weight"])
        self.assertIn("cos", p["buffers"])
        self.assertEqual(p["params"]["lin.weight"].data_ptr(), lay.lin.weight.data_ptr())   # in memory, not copied
        self.assertEqual(index["params"]["lin.weight"], [[2, 4], "float32", [4, 1]])
        self.assertEqual(index["layer_class"], p["layer_class"])
        self.assertEqual(ctor["extras"]["buf"], {"shape": [2, 2], "dtype": "int32", "share_id": 0})
        self.assertEqual(p["ctor_skipped"], ["attrs:buf"])                     # a parent tensor: not in the payload
        self.assertEqual(index["nbytes"], 4 * (8 + 2) + 4 * 3)


@unittest.skipIf(torch is None, "needs torch")
class DeterministicMoeTest(unittest.TestCase):
    """prefix_moe topk_split: in a prefix layer the runner is called once per routed slot (topk 1, AITER_KSPLIT=1
    only around those calls) and the slot outputs are summed in fp32 in slot order; layer L's calls are untouched."""

    @contextlib.contextmanager
    def _fake_aiter(self):
        calls = []

        @dataclasses.dataclass
        class RunnerInput:
            hidden_states: object
            topk_ids: object
            topk_weights: object
            output: object = None

        @dataclasses.dataclass
        class RunnerOutput:
            hidden_states: object

        class Core:
            config = types.SimpleNamespace(no_combine=False)

            def run(self, ri, qi, st, hooks=None):
                calls.append((tuple(ri.topk_ids.shape), os.environ.get("AITER_KSPLIT")))
                # each expert e adds weight * (e + 1) to every element (bf16, like the deployed output)
                out = (ri.topk_weights * (ri.topk_ids.float() + 1)).sum(-1, keepdim=True)
                return RunnerOutput(hidden_states=(ri.hidden_states.float() * 0 + out).to(torch.bfloat16))
        mod = types.ModuleType("sglang.srt.layers.moe.moe_runner.aiter")
        mod.AiterRunnerCore, mod.AiterRunnerOutput, mod.AiterRunnerInput = Core, RunnerOutput, RunnerInput
        names = ["sglang", "sglang.srt", "sglang.srt.layers", "sglang.srt.layers.moe", "sglang.srt.layers.moe.moe_runner"]
        mods = {n: types.ModuleType(n) for n in names}
        mods["sglang.srt.layers.moe.moe_runner"].aiter = mod
        saved = {n: sys.modules.get(n) for n in names + [mod.__name__]}
        sys.modules.update(mods)
        sys.modules[mod.__name__] = mod
        try:
            yield mod, calls
        finally:
            for n, m in saved.items():
                if m is None:
                    sys.modules.pop(n, None)
                else:
                    sys.modules[n] = m

    def test_split_and_fixed_order_sum(self):
        with self._fake_aiter() as (A, calls):
            gen = types.SimpleNamespace(in_prefix=False, moe_calls=0)
            orig = A.AiterRunnerCore.run
            ri = A.AiterRunnerInput(hidden_states=torch.zeros(3, 4, dtype=torch.bfloat16),
                                    topk_ids=torch.tensor([[0, 5], [2, 1], [7, 7]], dtype=torch.int32),
                                    topk_weights=torch.tensor([[0.5, 0.25], [1.0, 2.0], [0.1, 0.2]]))
            os.environ.pop("AITER_KSPLIT", None)
            with PLS.deterministic_moe(gen):
                core = A.AiterRunnerCore()
                out_l = core.run(ri, None, {})                 # layer L: the deployed call, as is
                self.assertEqual(calls, [((3, 2), None)])
                gen.in_prefix = True
                out_p = core.run(ri, None, {})
            self.assertIs(A.AiterRunnerCore.run, orig)         # restored
            self.assertEqual(calls[1:], [((3, 1), "1"), ((3, 1), "1")])
            self.assertNotIn("AITER_KSPLIT", os.environ)
            self.assertEqual(gen.moe_calls, 1)
            want = torch.tensor([0.5 * 1 + 0.25 * 6, 1.0 * 3 + 2.0 * 2, 0.1 * 8 + 0.2 * 8])
            self.assertTrue(torch.allclose(out_p.hidden_states.float()[:, 0], want, rtol=1e-2))
            self.assertEqual(out_p.hidden_states.dtype, torch.bfloat16)
            self.assertTrue(torch.allclose(out_l.hidden_states.float(), out_p.hidden_states.float(), rtol=1e-2))

    @contextlib.contextmanager
    def _fake_fused_moe(self):
        """A fake ``aiter.fused_moe`` whose stage choice the runner's calls go through (1-stage above 32 tokens)."""
        Md = collections.namedtuple("Md", "path run_1stage")
        fm = types.ModuleType("aiter.fused_moe")
        fm.get_2stage_cfgs = lambda token, *a, **k: Md("1stage" if token > 32 else "2stage", token > 32)
        pkg = types.ModuleType("aiter")
        pkg.fused_moe = fm
        saved = {n: sys.modules.get(n) for n in ("aiter", "aiter.fused_moe")}
        sys.modules.update({"aiter": pkg, "aiter.fused_moe": fm})
        try:
            yield fm
        finally:
            for n, m in saved.items():
                if m is None:
                    sys.modules.pop(n, None)
                else:
                    sys.modules[n] = m

    def _run_modes(self, prefill, M=40):
        with self._fake_aiter() as (A, calls), self._fake_fused_moe() as fm:
            paths = []

            def run(core, ri, qi, st, hooks=None):          # the runner asks aiter for its stage choice per call
                paths.append(fm.get_2stage_cfgs(ri.topk_ids.shape[0], 4096).path)
                return A.RunnerOutput_(ri)
            A.RunnerOutput_ = lambda ri: A.AiterRunnerOutput(
                hidden_states=(ri.topk_weights * (ri.topk_ids.float() + 1)).sum(-1, keepdim=True).to(torch.bfloat16))
            A.AiterRunnerCore.run = run
            gen = types.SimpleNamespace(in_prefix=False, moe_calls=0, moe_forced=None)
            ri = A.AiterRunnerInput(hidden_states=torch.zeros(M, 4, dtype=torch.bfloat16),
                                    topk_ids=torch.randint(0, 8, (M, 3), dtype=torch.int32),
                                    topk_weights=torch.rand(M, 3))
            ctx = PLS.deterministic_moe(gen) if prefill is None else PLS.deterministic_moe(gen, prefill)
            with ctx:
                core = A.AiterRunnerCore()
                core.run(ri, None, {})                   # layer L
                gen.in_prefix = True
                core.run(ri, None, {})                   # prefix: 3 topk-1 calls
                one = dataclasses.replace(ri, topk_ids=ri.topk_ids[:, :1], topk_weights=ri.topk_weights[:, :1])
                core.run(one, None, {})                  # a prefix call that is topk 1 already
            self.assertEqual(fm.get_2stage_cfgs.__name__, "<lambda>")  # restored
            return paths, gen

    def test_legacy_mode_leaves_the_stage_choice_alone(self):
        for prefill in (None, "aiter_default"):
            paths, gen = self._run_modes(prefill)
            self.assertEqual(paths, ["1stage"] * 5)
            self.assertIsNone(gen.moe_forced)

    def test_two_stage_mode_only_in_prefix_calls(self):
        paths, gen = self._run_modes("two_stage")
        self.assertEqual(paths, ["1stage"] + ["2stage"] * 4)           # layer L keeps the deployed choice
        self.assertEqual(gen.moe_forced, {"forced": 4, "buckets": [40]})
        paths, gen = self._run_modes("two_stage", M=8)                   # small M: already 2-stage, nothing forced
        self.assertEqual(paths, ["2stage"] * 5)
        self.assertEqual(gen.moe_forced, {})

    def test_unknown_prefill_mode_refused(self):
        with self._fake_aiter() as (A, _calls):
            with self.assertRaises(PLS.PrefixError):
                with PLS.deterministic_moe(types.SimpleNamespace(in_prefix=False, moe_calls=0), "x"):
                    pass

    def test_unsupported_calls_refused(self):
        with self._fake_aiter() as (A, _calls):
            gen = types.SimpleNamespace(in_prefix=True, moe_calls=0)
            ri = A.AiterRunnerInput(hidden_states=torch.zeros(1, 4), topk_ids=torch.zeros(1, 2, dtype=torch.int32),
                                    topk_weights=torch.ones(1, 2), output=torch.zeros(1, 4))
            with PLS.deterministic_moe(gen), self.assertRaises(PLS.PrefixError):
                A.AiterRunnerCore().run(ri, None, {})


class ReadsTest(unittest.TestCase):
    def test_reads_declared_and_scanned_by_the_image_test(self):
        sys.path.insert(0, _HERE)
        try:
            import test_frameworks_sglang_image as T
        finally:
            sys.path.pop(0)
        self.assertIn("prefix_live_sglang.py", T.READERS)
        reads = T._reads()
        self.assertIn("get_schedule", reads["sglang.srt.runtime_context"])
        self.assertIn("ModelRunner._forward_raw", reads["sglang.srt.model_executor.model_runner"])
        self.assertIn("AiterRunnerCore.run", reads["sglang.srt.layers.moe.moe_runner.aiter"])


if __name__ == "__main__":
    unittest.main()
