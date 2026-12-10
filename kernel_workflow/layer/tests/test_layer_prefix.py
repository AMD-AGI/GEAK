"""CPU tests of the layer's served module prefix (``freeze_spec.prefix`` -> the generated cases.py):
``served_prefix.infer`` (checkpoint weight names through the architecture's ``hf_to_vllm_mapper``),
``freeze_layer.resolve_prefix`` / ``init`` (resolved once, written into the spec), ``freeze_layer.layer_prefix``
(the capture / generate steps: no silent fallback) and the KF pack's module path field (``from-kf``).

A model that wraps its text decoder (GLM-5.3-Flash: checkpoint ``model.language_model.layers.4``, served
``language_model.model.layers.4``) registers its modules under that path; a layer rebuilt as ``model.layers.<i>``
misses the quantization ignore lists (``modules_to_not_convert``) and its bf16 projections are built FP8
(``layer weights do not match: missing=[... weight_scale_inv]``).
"""

import contextlib
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import freeze_layer as FL  # noqa: E402
import freeze_plan as FP  # noqa: E402
import served_prefix as SP  # noqa: E402

PACK = os.path.join(_HERE, "fixtures", "kf_pack_min")


def _res(*keys):
    return {"ranks": [{"kv_caches": [{"key": k} for k in keys]}, {"kv_caches": [{"key": k} for k in keys]}]}


class _PrefixMapper:
    """A WeightsMapper-shaped object with rules only (served_prefix applies vLLM's order itself)."""

    def __init__(self, prefix=None, substr=None):
        self.orig_to_new_prefix = dict(prefix or {})
        self.orig_to_new_substr = dict(substr or {})


class _MethodMapper(_PrefixMapper):
    """vLLM's own API: map_name (and get_rename_mapper)."""

    def get_rename_mapper(self):
        return self

    def map_name(self, key):
        for p, n in self.orig_to_new_prefix.items():
            if key.startswith(p):
                if n is None:
                    return None
                key = n + key[len(p):]
        return key


def _arch(mapper=None, name="FakeForConditionalGeneration"):
    attrs = {} if mapper is None else {"hf_to_vllm_mapper": mapper}
    cls = type(name, (), attrs)
    return lambda _model_dir, *_: (cls, f"vLLM architecture {name}")


def _no_arch(_model_dir, *_):
    return None, "vLLM's model registry is not importable here"


# GLM-5.3-Flash style: the text decoder under model.language_model, a vision tower beside it
GLM53_NAMES = ["lm_head.weight", "model.language_model.embed_tokens.weight", "model.language_model.norm.weight",
               "model.language_model.layers.4.input_layernorm.weight",
               "model.language_model.layers.4.self_attn.q_proj.weight",
               "model.language_model.layers.4.mlp.experts.0.down_proj.weight",
               "model.language_model.layers.4.mlp.experts.0.down_proj.weight_scale_inv",
               "model.language_model.layers.40.input_layernorm.weight",
               "model.visual.blocks.4.attn.qkv.weight", "model.visual.layers.4.mlp.fc1.weight",
               "model.language_model.mtp.layers.4.eh_proj.weight"]
GLM53_MAPPER = {"model.language_model.": "language_model.model.", "model.visual.": "visual.",
                "lm_head.": "language_model.lm_head."}


class _CkptCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.model = os.path.join(self.tmp, "model")
        os.makedirs(self.model)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def ckpt(self, names, arch="FakeForConditionalGeneration", index=True):
        with open(os.path.join(self.model, "config.json"), "w") as fh:
            json.dump({"architectures": [arch]}, fh)
        if index:
            with open(os.path.join(self.model, SP.INDEX), "w") as fh:
                json.dump({"metadata": {}, "weight_map": {n: "model-00001-of-00001.safetensors" for n in names}}, fh)
        else:
            hdr = json.dumps({"__metadata__": {}, **{n: {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}
                                                      for n in names}}).encode()
            with open(os.path.join(self.model, "model.safetensors"), "wb") as fh:
                fh.write(struct.pack("<Q", len(hdr)) + hdr + b"\0\0")


class InferTest(_CkptCase):
    def test_glm53_wrapped_text_model_through_the_mapper(self):
        self.ckpt(GLM53_NAMES)
        for m in (_PrefixMapper(GLM53_MAPPER), _MethodMapper(GLM53_MAPPER)):
            r = SP.infer(self.model, 4, "vllm", load_arch=_arch(m))
            self.assertEqual(r["prefix"], "language_model.model.layers.4")
            self.assertEqual(r["source"], SP.CHECKPOINT)
            self.assertIn("model.language_model.layers.4", r["evidence"])

    def test_plain_checkpoint_under_a_model_to_language_model_mapper(self):
        # the task's example: the checkpoint says model.layers.N, the architecture maps model. -> language_model.model.
        self.ckpt(["model.layers.4.self_attn.q_proj.weight", "model.layers.4.mlp.gate.weight", "lm_head.weight"])
        r = SP.infer(self.model, 4, "vllm", load_arch=_arch(_PrefixMapper({"model.": "language_model.model."})))
        self.assertEqual(r["prefix"], "language_model.model.layers.4")

    def test_plain_model_layers(self):
        self.ckpt(["model.layers.2.self_attn.qkv_proj.weight", "model.layers.20.mlp.down_proj.weight"], index=False)
        self.assertEqual(SP.infer(self.model, 2, "vllm", load_arch=_arch(None))["prefix"], "model.layers.2")
        # no architecture class here (CPU host): a plain name has nothing to rename
        self.assertEqual(SP.infer(self.model, 2, "vllm", load_arch=_no_arch)["prefix"], "model.layers.2")

    def test_wrapped_name_without_a_mapper_class_is_an_error(self):
        self.ckpt(GLM53_NAMES)
        with self.assertRaises(SP.PrefixUnresolved) as cm:
            SP.infer(self.model, 4, "vllm", load_arch=_no_arch)
        self.assertTrue(str(cm.exception).startswith("LAYER_PREFIX_UNRESOLVED:"))
        self.assertIn("--prefix", str(cm.exception))
        self.assertFalse(cm.exception.no_names)

    def test_ambiguous_and_missing_layer_are_errors(self):
        self.ckpt(["a.layers.3.attn.weight", "b.layers.3.attn.weight"])
        with self.assertRaises(SP.PrefixUnresolved) as cm:
            SP.infer(self.model, 3, "vllm", load_arch=_arch(None))
        self.assertIn("ambiguous", str(cm.exception))
        self.ckpt(["model.layers.30.attn.weight"])
        with self.assertRaises(SP.PrefixUnresolved) as cm:
            SP.infer(self.model, 3, "vllm", load_arch=_arch(None))
        self.assertIn("no weight of decoder layer 3", str(cm.exception))
        self.ckpt(["model.layers.3.attn.weight"])
        with self.assertRaises(SP.PrefixUnresolved) as cm:      # the mapper drops the layer
            SP.infer(self.model, 3, "vllm", load_arch=_arch(_PrefixMapper({"model.layers.": None})))
        self.assertIn("drops or moves", str(cm.exception))

    def test_no_checkpoint_names(self):
        with self.assertRaises(SP.PrefixUnresolved) as cm:
            SP.infer(self.model, 1, "vllm", load_arch=_arch(None))
        self.assertTrue(cm.exception.no_names)
        with self.assertRaises(SP.PrefixUnresolved):
            SP.infer("/nonexistent/model", 1, "vllm")

    def test_sglang_keeps_its_default_only_when_unambiguous(self):
        self.assertEqual(SP.infer(self.model, 0, "sglang")["prefix"], "model.layers.0")       # no names
        self.ckpt(["layers.0.attn.wq_a.weight", "layers.1.ffn.gate.weight"])                   # DeepSeek-V4 raw
        self.assertEqual(SP.infer(self.model, 0, "sglang")["prefix"], "model.layers.0")
        self.ckpt(["model.layers.0.self_attn.q_proj.weight"])
        r = SP.infer(self.model, 0, "sglang")
        self.assertEqual((r["prefix"], r["source"]), ("model.layers.0", SP.SGLANG_DEFAULT))
        # a wrapped (VL) checkpoint: SGLang renames it in load_weights and builds model.layers.<i> -- kept, flagged
        self.ckpt(["model.language_model.layers.0.self_attn.q_proj.weight"])
        r = SP.infer(self.model, 0, "sglang")
        self.assertEqual((r["prefix"], r["source"]), ("model.layers.0", SP.SGLANG_DEFAULT))
        self.assertIn("model.language_model.layers.0", r["evidence"])
        self.assertIn("unverified", r["evidence"])

    def test_hint_is_framework_specific(self):
        self.assertIn("language_model.model.layers.<index>", str(SP.PrefixUnresolved("x")))
        e = str(SP.PrefixUnresolved("x", framework="sglang"))
        self.assertTrue(e.startswith("LAYER_PREFIX_UNRESOLVED:"))
        self.assertIn("model.layers.<index>", e)
        self.assertNotIn("language_model.model.layers", e)

    def test_map_name_rules(self):
        m = _PrefixMapper({"model.language_model.": "language_model.model.", "model.": "language_model.model."})
        self.assertEqual(SP.map_name(m, "model.language_model.layers.1.x"), "language_model.model.layers.1.x")
        self.assertEqual(SP.map_name(m, "model.layers.1.x"), "language_model.model.layers.1.x")
        self.assertEqual(SP.map_name(_PrefixMapper(substr={".attn.": ".self_attn."}), "m.layers.1.attn.w"),
                         "m.layers.1.self_attn.w")
        self.assertEqual(SP.map_name(None, "x"), "x")


class LayerPrefixTest(_CkptCase):
    def test_explicit_prefix_wins(self):
        self.assertEqual(FL.layer_prefix({"index": 3, "prefix": "x.layers.3"},
                                         _res("language_model.model.layers.3.self_attn.attn")), "x.layers.3")
        self.assertEqual(FL.layer_prefix({"index": 3, "prefix": "x.layers.3", "prefix_source": "explicit"},
                                         _res("language_model.model.layers.3.self_attn.attn")), "x.layers.3")

    def test_wrapped_text_model(self):
        res = _res("language_model.model.layers.3.self_attn.attn",
                   "language_model.model.layers.3.self_attn.attn.index_cache")
        self.assertEqual(FL.layer_prefix({"index": 3}, res), "language_model.model.layers.3")

    def test_plain_model_unchanged(self):
        self.assertEqual(FL.layer_prefix({"index": 1}, _res("model.layers.1.self_attn.attn")), "model.layers.1")

    def test_no_capture_names_and_no_checkpoint_is_an_error_not_a_fallback(self):
        # the lite capture path: no capture result yet; before this fix it silently became model.layers.<i>
        for spec, res in (({"index": 2}, None), ({"index": 2}, {"ranks": [{}]}),
                          ({"index": 3}, _res("model.layers.30.self_attn.attn")),
                          ({"index": 3}, _res("a.layers.3.attn", "b.layers.3.attn"))):
            with self.assertRaises(SP.PrefixUnresolved) as cm:
                FL.layer_prefix(dict(spec, model=self.model), res)
            self.assertIn("LAYER_PREFIX_UNRESOLVED:", str(cm.exception))

    def test_old_spec_without_prefix_infers_from_the_checkpoint(self):
        self.ckpt(GLM53_NAMES)
        with mock.patch.object(SP, "vllm_architecture_class", _arch(_PrefixMapper(GLM53_MAPPER))):
            self.assertEqual(FL.layer_prefix({"index": 4, "model": self.model, "prefix": ""}),
                             "language_model.model.layers.4")

    def test_capture_names_replace_an_inferred_prefix(self):
        # the capture's KV cache names are the served model's constructor prefix (MiMo: model.layers.<i> under a
        # language_model wrapper); the capture already replayed a multi-cache layer under them
        # (cases_vllm.recorded_prefix): generate takes them, with a note -- it does not fail after the capture
        spec = {"index": 4, "prefix": "language_model.model.layers.4", "prefix_source": "checkpoint"}
        self.assertEqual(FL.layer_prefix(spec), "language_model.model.layers.4")      # the lite capture path
        notes = []
        self.assertEqual(FL.layer_prefix(spec, _res("language_model.model.layers.4.self_attn.attn"), notes=notes),
                         "language_model.model.layers.4")
        self.assertEqual(notes, [])
        self.assertEqual(FL.layer_prefix(spec, _res("model.layers.4.self_attn.attn"), notes=notes), "model.layers.4")
        self.assertEqual(len(notes), 1)
        self.assertIn("replaces the checkpoint prefix language_model.model.layers.4", notes[0])
        # explicit --prefix still wins
        self.assertEqual(FL.layer_prefix(dict(spec, prefix_source="explicit"), _res("model.layers.4.self_attn.attn")),
                         "language_model.model.layers.4")

    def _facts(self, task, *infos):
        os.makedirs(os.path.join(task, "facts"), exist_ok=True)
        for r, info in enumerate(infos):
            with open(os.path.join(task, "facts", f"prefix_rank{r}.json"), "w") as fh:
                json.dump(info, fh)

    def test_single_cache_layer_uses_the_capture_facts(self):
        # a single-cache capture records no kv_caches: the vehicle's constructor prefix (facts) is the served name
        task = os.path.join(self.tmp, "task")
        spec = {"index": 4, "prefix": "model.layers.4", "prefix_source": "checkpoint", "model": self.model}
        self._facts(task, *[{"prefix": "language_model.model.layers.4", "prefix_registered": True, "index": 4}] * 2)
        notes = []
        self.assertEqual(FL.layer_prefix(spec, {"ranks": [{}, {}]}, task=task, notes=notes),
                         "language_model.model.layers.4")
        self.assertIn("constructor prefix (facts)", notes[0])
        # facts agree -> no note; facts of another layer / a module path only / ranks disagree -> not used
        self.assertEqual(FL.served_facts_prefix(task, 4), "language_model.model.layers.4")
        self.assertIsNone(FL.served_facts_prefix(task, 5))
        self._facts(task, {"prefix": "language_model.model.layers.4", "prefix_registered": False, "index": 4})
        os.remove(os.path.join(task, "facts", "prefix_rank1.json"))
        self.assertIsNone(FL.served_facts_prefix(task, 4))
        self._facts(task, {"prefix": "a.layers.4", "index": 4}, {"prefix": "b.layers.4", "index": 4})
        self.assertIsNone(FL.served_facts_prefix(task, 4))
        self.assertEqual(FL.layer_prefix(spec, None, task=task), "model.layers.4")
        self.assertIsNone(FL.served_facts_prefix(os.path.join(self.tmp, "nope"), 4))


class InitTest(_CkptCase):
    INIT = ["init", "--kind", "k", "--target", "m:C", "--index", "4", "--layer-indices", "4", "--tp", "1",
            "--tp-groups", "0", "--gpu-pool", "0", "--contexts", "1024", "--gpu-lock", "/bin/true",
            "--framework", "vllm"]

    def setUp(self):
        super().setUp()
        env = mock.patch.dict(os.environ, {"MK_FW_DETECT": "off"})
        env.start()
        self.addCleanup(env.stop)
        self.task = os.path.join(self.tmp, "task")

    def _init(self, *extra, arch=None):
        err = io.StringIO()
        with mock.patch.object(SP, "vllm_architecture_class", arch or _no_arch), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            try:
                rc = FL.main(self.INIT + ["--task", self.task, "--model", self.model] + list(extra)
                             + ["--", "--enforce-eager"])
            except SystemExit as exc:
                rc = exc.code
        return rc, err.getvalue()

    def _spec(self):
        with open(os.path.join(self.task, "freeze_spec.json")) as fh:
            return json.load(fh)

    def test_init_writes_the_inferred_prefix(self):
        self.ckpt(GLM53_NAMES)
        rc, err = self._init(arch=_arch(_PrefixMapper(GLM53_MAPPER)))
        self.assertEqual(rc, 0, err)
        s = self._spec()
        self.assertEqual((s["prefix"], s["prefix_source"]), ("language_model.model.layers.4", "checkpoint"))
        # capture (no capture result) and generate (the capture's names) use the same prefix
        self.assertEqual(FL.layer_prefix(s), "language_model.model.layers.4")
        self.assertEqual(FL.layer_prefix(s, _res("language_model.model.layers.4.attn")), "language_model.model.layers.4")

    def test_init_fails_when_it_cannot_infer(self):
        self.ckpt(GLM53_NAMES)
        rc = self._init()[0]
        self.assertIn("LAYER_PREFIX_UNRESOLVED:", str(rc))
        self.assertFalse(os.path.exists(os.path.join(self.task, "freeze_spec.json")))

    def test_explicit_prefix_is_not_inferred(self):
        self.ckpt(GLM53_NAMES)
        rc, err = self._init("--prefix", "language_model.model.layers.4")
        self.assertEqual(rc, 0, err)
        s = self._spec()
        self.assertEqual((s["prefix"], s["prefix_source"]), ("language_model.model.layers.4", "explicit"))

    def test_unreadable_checkpoint_defers_to_capture(self):
        rc, err = self._init()
        self.assertEqual(rc, 0, err)
        s = self._spec()
        self.assertEqual((s["prefix"], s["prefix_source"]), ("", "unresolved"))
        with self.assertRaises(SP.PrefixUnresolved):
            FL.layer_prefix(s)


class PackPrefixTest(unittest.TestCase):
    def test_from_pack_fields(self):
        self.assertEqual(SP.from_pack({}, 4), (None, None))
        self.assertEqual(SP.from_pack({"live_call_path": {"summary": "text"}}, 4), (None, None))
        self.assertEqual(SP.from_pack({"live_call_path": {"module_path": "language_model.model.layers.8"}}, 4),
                         ("language_model.model.layers.4", "meta.live_call_path.module_path"))
        self.assertEqual(SP.from_pack({"layer_prefix": "language_model.model.layers.{index}"}, 4),
                         ("language_model.model.layers.4", "meta.layer_prefix"))
        self.assertEqual(SP.from_pack({"live_call_path": "model.layers.0"}, 2), ("model.layers.2", "meta.live_call_path"))
        self.assertEqual(SP.from_pack({"module_path": "not a module path"}, 2), (None, None))

    def test_from_kf_takes_the_packs_module_path(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        pack, model = os.path.join(tmp, "pack"), os.path.join(tmp, "model")
        os.makedirs(model)
        shutil.copytree(PACK, pack)
        with open(os.path.join(pack, "meta.json")) as fh:
            meta = json.load(fh)
        for c in meta["cases"]:
            c["step_type"] = "decode"
        meta["live_call_path"]["module_path"] = "model.layers.7"
        with open(os.path.join(pack, "meta.json"), "w") as fh:
            json.dump(meta, fh)
        base = ["from-kf", pack, "--model", model, "--gpu-lock", os.path.join(tmp, "lock"), "--gpu-pool", "2",
                "--tp-groups", "4+5"]
        with mock.patch.dict(os.environ, {"MK_FW_DETECT": "off"}), contextlib.redirect_stdout(io.StringIO()):
            out = os.path.join(tmp, "t1", "freeze_spec.json")
            self.assertEqual(FP.main(base + ["--out", out]), 0)
            s = json.load(open(out))
            self.assertEqual((s["prefix"], s["prefix_source"]), ("model.layers.0", "kf_pack"))
            self.assertIn("meta.live_call_path.module_path", s["prefix_evidence"])
            out = os.path.join(tmp, "t2", "freeze_spec.json")
            self.assertEqual(FP.main(base + ["--out", out, "--prefix", "x.layers.0"]), 0)
            s = json.load(open(out))
            self.assertEqual((s["prefix"], s["prefix_source"]), ("x.layers.0", "explicit"))


class BuildPrefixCheckTest(unittest.TestCase):
    """cases_vllm.LayerEnv.build: a single-cache layer rebuilt under another prefix than the vehicle's constructor
    prefix is refused (the lite replay's quantization ignore lists would be keyed on the wrong name)."""

    def test_check(self):
        import cases_vllm as CV
        info = {"prefix": "language_model.model.layers.4", "prefix_registered": True, "index": 4}
        CV.check_build_prefix("language_model.model.layers.4", info)                      # agrees
        CV.check_build_prefix("model.layers.4", info, recorded="language_model.model.layers.4")   # multi-cache
        CV.check_build_prefix("model.layers.4", dict(info, prefix_registered=False))     # module path only
        CV.check_build_prefix("model.layers.4", {})                                        # no vehicle info
        with self.assertRaises(ValueError) as cm:
            CV.check_build_prefix("model.layers.4", info)
        self.assertTrue(str(cm.exception).startswith("LAYER_PREFIX_UNRESOLVED:"))
        self.assertIn("--prefix language_model.model.layers.4", str(cm.exception))


class _Proc:
    def __init__(self, stdout="", stderr="", returncode=0):
        self.stdout, self.stderr, self.returncode = stdout, stderr, returncode


class ArchLookupTest(_CkptCase):
    """The vLLM registry lookup runs in a child with no GPU visible (init / from-kf are controllers)."""

    def test_child_env_and_result(self):
        seen = {}

        def run(cmd, env=None, **kw):
            seen.update(cmd=cmd, env=env, kw=kw)
            out = {"class": "Glm5NextForConditionalGeneration", "why": "vLLM architecture Glm5Next",
                   "has_mapper": True, "map": {"model.language_model.layers.4.x": "language_model.model.layers.4.x"}}
            return _Proc("INFO noise\n" + SP.ARCH_TOKEN + json.dumps(out) + "\n")
        with mock.patch.dict(os.environ, {SP.ARCH_TIMEOUT_ENV: "42"}):
            cls, why = SP.vllm_architecture_class(self.model, 4, runner=run)
        for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
            self.assertEqual(seen["env"][k], "")
        self.assertEqual(seen["kw"]["timeout"], 42.0)
        self.assertIn("--arch-map", seen["cmd"])
        self.assertEqual(cls.__name__, "Glm5NextForConditionalGeneration")
        self.assertEqual(SP.map_name(cls.hf_to_vllm_mapper, "model.language_model.layers.4.x"),
                         "language_model.model.layers.4.x")
        # the whole inference through the child's table
        self.ckpt(GLM53_NAMES)
        table = {n: SP.map_name(_PrefixMapper(GLM53_MAPPER), n)
                 for ns in SP.layer_names(GLM53_NAMES, 4).values() for n in ns}
        run2 = lambda *a, **k: _Proc(SP.ARCH_TOKEN + json.dumps(  # noqa: E731
            {"class": "G", "why": "w", "has_mapper": True, "map": table}))
        r = SP.infer(self.model, 4, "vllm",
                     load_arch=lambda m, i: SP.vllm_architecture_class(m, i, runner=run2))
        self.assertEqual(r["prefix"], "language_model.model.layers.4")

    def test_child_failures_carry_the_reason(self):
        cls, why = SP.vllm_architecture_class(self.model, 4, runner=lambda *a, **k: _Proc(
            SP.ARCH_TOKEN + json.dumps({"class": None, "why": "G: ImportError: no aiter"})))
        self.assertIsNone(cls)
        self.assertIn("ImportError: no aiter", why)
        cls, why = SP.vllm_architecture_class(self.model, 4, runner=lambda *a, **k: _Proc("", "Traceback\nBoom", 1))
        self.assertIsNone(cls)
        self.assertIn("Boom", why)

        def slow(*a, **k):
            import subprocess
            raise subprocess.TimeoutExpired(a[0], 1)
        self.assertIn(SP.ARCH_TIMEOUT_ENV, SP.vllm_architecture_class(self.model, 4, runner=slow)[1])

    def test_registry_class_uses_the_entry_and_keeps_the_import_error(self):
        import types

        class Entry:
            def __init__(self, cls=None, exc=None):
                self.cls, self.exc = cls, exc

            def load_model_cls(self):
                if self.exc:
                    raise self.exc
                return self.cls
        Good = type("Good", (), {})
        reg = types.SimpleNamespace(models={"Bad": Entry(exc=ImportError("no aiter")), "Good": Entry(Good)})
        mods = {n: types.ModuleType(n) for n in ("vllm", "vllm.model_executor", "vllm.model_executor.models",
                                                 "vllm.model_executor.models.registry")}
        mods["vllm.model_executor.models.registry"].ModelRegistry = reg
        with mock.patch.dict(sys.modules, mods):
            with open(os.path.join(self.model, "config.json"), "w") as fh:
                json.dump({"architectures": ["Bad", "Good"]}, fh)
            self.assertIs(SP.registry_class(self.model)[0], Good)
            with open(os.path.join(self.model, "config.json"), "w") as fh:
                json.dump({"architectures": ["Bad", "Missing"]}, fh)
            cls, why = SP.registry_class(self.model)
            self.assertIsNone(cls)
            self.assertIn("Bad: ImportError: no aiter", why)
            self.assertIn("Missing: not registered", why)


class MismatchTextTest(unittest.TestCase):
    def test_layer_weights_text_is_kept(self):
        import inspect
        import layer_capture
        src = inspect.getsource(layer_capture)
        self.assertIn('f"layer weights do not match: missing=', src)
        self.assertIn("weight_scale(_inv)?", src)


if __name__ == "__main__":
    unittest.main()
