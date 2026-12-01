"""prune_checkpoint, layer_capture extras (KV window, weights, flush/arm) and frameworks serve helpers (CPU)."""

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
import types
import unittest

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
sys.path.insert(0, _SCRIPTS)

try:
    import torch
    from torch import nn
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
try:
    import safetensors  # noqa: F401
    HAVE_ST = True
except ImportError:
    HAVE_ST = False

import prune_checkpoint as PC  # noqa: E402
import frameworks as FW  # noqa: E402  (serve_command / is_multimodal, moved from capture_layer)


class PruneRulesTest(unittest.TestCase):
    def test_decoder_layer_keys(self):
        self.assertEqual(PC.decoder_layer("model.layers.7.mlp.experts.3.up_proj.weight"), 7)
        self.assertEqual(PC.decoder_layer("language_model.model.layers.2.self_attn.qkv_proj.weight"), 2)
        self.assertEqual(PC.decoder_layer("model.language_model.layers.4.x"), 4)
        self.assertIsNone(PC.decoder_layer("model.mtp.layers.0.x"))
        self.assertIsNone(PC.decoder_layer("visual.blocks.3.attn.weight"))
        self.assertIsNone(PC.decoder_layer("audio_encoder.input_local_transformer.layers.1.w"))
        self.assertIsNone(PC.decoder_layer("model.embed_tokens.weight"))

    def test_keep_key(self):
        self.assertTrue(PC.keep_key("model.layers.1.w", 2))
        self.assertFalse(PC.keep_key("model.layers.2.w", 2))
        self.assertFalse(PC.keep_key("model.mtp.layers.0.w", 2))
        self.assertTrue(PC.keep_key("model.mtp.layers.0.w", 2, keep_mtp=True))
        self.assertTrue(PC.keep_key("lm_head.weight", 2))

    def test_prune_config_truncates_every_per_layer_list(self):
        cfg = {"num_hidden_layers": 4, "hybrid_layer_pattern": [0, 1, 1, 0], "moe_layer_freq": [0, 1, 1, 1],
               "architectures": ["X"], "text_config": {"num_hidden_layers": 4, "layer_types": ["a"] * 4}}
        out = PC.prune_config(cfg, 2)
        self.assertEqual(out["num_hidden_layers"], 2)
        self.assertEqual(out["hybrid_layer_pattern"], [0, 1])
        self.assertEqual(out["moe_layer_freq"], [0, 1])
        self.assertEqual(out["architectures"], ["X"])
        self.assertEqual(out["text_config"]["layer_types"], ["a", "a"])
        self.assertEqual(cfg["num_hidden_layers"], 4, "input untouched")
        with self.assertRaises(ValueError):
            PC.prune_config(cfg, 5)

    def test_keep_for_layer_keeps_every_layer_kind(self):
        # MiMo: layer 0 alone is full attention only, and its KV block drops from 32 to 16.
        cfg = {"num_hidden_layers": 6, "hybrid_layer_pattern": [0, 1, 1, 1, 1, 0],
               "moe_layer_freq": [0, 1, 1, 1, 1, 1], "rope_theta_per_layer": [1, 2, 3, 4, 5, 6]}
        self.assertEqual(PC.keep_for_layer(cfg, 0), 2)
        self.assertEqual(PC.keep_for_layer(cfg, 5), 6)
        self.assertEqual(PC.keep_for_layer(cfg, 1), 3)
        nested = {"text_config": {"num_hidden_layers": 4, "layer_types": ["full", "full", "full", "linear"]}}
        self.assertEqual(PC.keep_for_layer(nested, 0), 4)
        # one layer past ``layer`` so it is not the truncated model's last layer (GLM-5.3's mHC final branch)
        self.assertEqual(PC.keep_for_layer({"num_hidden_layers": 4}, 0), 2)
        self.assertEqual(PC.keep_for_layer({"num_hidden_layers": 4}, 3), 4)


@unittest.skipUnless(HAVE_TORCH and HAVE_ST, "needs torch + safetensors")
class PruneBuildTest(unittest.TestCase):
    def _model(self, d):
        from safetensors.torch import save_file
        m = os.path.join(d, "model")
        os.makedirs(os.path.join(m, "assets"))
        wm = {}
        for shard in range(2):  # every layer spread over every shard, as in an EP checkpoint
            ts = {f"model.layers.{i}.mlp.experts.{shard}.w": torch.full((4,), float(10 * i + shard))
                  for i in range(4)}
            if shard == 0:
                ts.update({"model.embed_tokens.weight": torch.ones(8, 2), "lm_head.weight": torch.ones(8, 2),
                           "visual.blocks.0.w": torch.ones(3)})
            else:
                ts["model.mtp.layers.0.w"] = torch.ones(2)
            f = f"model_ep{shard}.safetensors"
            save_file(ts, os.path.join(m, f), metadata={"format": "pt"})
            wm.update({k: f for k in ts})
        with open(os.path.join(m, PC.INDEX), "w") as fh:
            json.dump({"metadata": {"total_size": 1, "save_format": "mxfp4"}, "weight_map": wm}, fh)
        with open(os.path.join(m, "config.json"), "w") as fh:
            json.dump({"num_hidden_layers": 4, "hybrid_layer_pattern": [0, 1, 1, 1]}, fh)
        open(os.path.join(m, "tokenizer.json"), "w").close()
        return m

    def test_prune_and_cache(self):
        from safetensors import safe_open
        with tempfile.TemporaryDirectory() as d:
            m = self._model(d)
            info = PC.prune(m, 2, os.path.join(d, "cache"), log=open(os.devnull, "w"))
            self.assertFalse(info["cached"])
            out = info["model_dir"]
            idx = json.load(open(os.path.join(out, PC.INDEX)))
            keys = set(idx["weight_map"])
            self.assertEqual(keys, {"model.layers.0.mlp.experts.0.w", "model.layers.0.mlp.experts.1.w",
                                    "model.layers.1.mlp.experts.0.w", "model.layers.1.mlp.experts.1.w",
                                    "model.embed_tokens.weight", "lm_head.weight", "visual.blocks.0.w"})
            self.assertEqual(idx["metadata"]["save_format"], "mxfp4")
            f = idx["weight_map"]["model.layers.1.mlp.experts.1.w"]
            with safe_open(os.path.join(out, f), framework="pt") as s:
                self.assertTrue(torch.equal(s.get_tensor("model.layers.1.mlp.experts.1.w"), torch.full((4,), 11.0)))
            cfg = json.load(open(os.path.join(out, "config.json")))
            self.assertEqual((cfg["num_hidden_layers"], cfg["hybrid_layer_pattern"]), (2, [0, 1]))
            self.assertTrue(os.path.islink(os.path.join(out, "tokenizer.json")))
            self.assertTrue(os.path.islink(os.path.join(out, "assets")))
            self.assertFalse(any(e.startswith("model_ep") for e in os.listdir(out)), "no source shard linked")
            again = PC.prune(m, 2, os.path.join(d, "cache"))
            self.assertTrue(again["cached"])
            self.assertEqual(again["model_dir"], out)


if HAVE_TORCH:
    import layer_capture as LC

    class Attn(nn.Module):
        def __init__(self, nb=32, bs=4, window=6):
            super().__init__()
            self.layer_name = "model.layers.1.self_attn.attn"
            self.sliding_window = window
            # DiffKV-like layout [num_blocks, kv_heads, block_size, dim]; block b holds value b.
            self.kv_cache = [torch.arange(nb, dtype=torch.float32).view(nb, 1, 1, 1).expand(nb, 2, bs, 3).clone()]
            self._k_scale = torch.tensor(0.5)

        def forward(self, x):
            return x

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_idx = 1
            self.self_attn = nn.Module()
            self.self_attn.attn = Attn()
            self.proj = nn.Linear(4, 4)
            self.register_buffer("table", torch.arange(3.0))
            self.packed = torch.arange(6, dtype=torch.uint8)  # plain tensor attribute

        def forward(self, x):
            return self.proj(self.self_attn.attn(x))


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class KvWindowTest(unittest.TestCase):
    def setUp(self):
        self.meta = types.SimpleNamespace(
            seq_lens=torch.tensor([10, 3], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
            slot_mapping=torch.tensor([9, 2]),
            block_table=torch.tensor([[7, 3, 20, 0, 0, 0], [5, 0, 0, 0, 0, 0]], dtype=torch.int32))
        fc = types.ModuleType("vllm.forward_context")
        fc.get_forward_context = lambda: types.SimpleNamespace(
            attn_metadata={"model.layers.1.self_attn.attn": self.meta})
        self._saved = {k: sys.modules.get(k) for k in ("vllm", "vllm.forward_context")}
        sys.modules["vllm"] = types.ModuleType("vllm")
        sys.modules["vllm.forward_context"] = fc
        os.environ["MK_CAPTURE_KV_BLOCK_SIZE"] = "4"

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        os.environ.pop("MK_CAPTURE_KV_BLOCK_SIZE", None)

    def test_records_the_window_pages_and_metadata(self):
        layer = Layer()
        rec = LC.kv_window_extra()(layer, (torch.zeros(2, 4),), {}, None)
        self.assertNotIn("_error", rec)
        self.assertEqual(rec["window"], 6)
        self.assertEqual(rec["block_size"], 4)
        self.assertEqual(rec["kv_block_dim"], 0)
        self.assertEqual(rec["block_table"].shape, (2, 3), "trimmed to the used blocks")
        a, b = rec["kv_window"]
        # seq 0: tokens 4..9 -> blocks 1..2 of its table = physical 3, 20.
        self.assertEqual((a["first_block"], a["block_ids"].tolist()), (1, [3, 20]))
        self.assertEqual(a["pages"][:, 0, 0, 0].tolist(), [3.0, 20.0])
        self.assertEqual((b["first_block"], b["block_ids"].tolist()), (0, [5]))
        self.assertEqual(float(rec["k_scale"]), 0.5)

    def test_block_size_comes_from_the_layer_cache_layout(self):
        os.environ.pop("MK_CAPTURE_KV_BLOCK_SIZE", None)
        cfg = types.ModuleType("vllm.config")
        cfg.get_current_vllm_config = lambda: types.SimpleNamespace(
            cache_config=types.SimpleNamespace(block_size=16))
        sys.modules["vllm.config"] = cfg
        try:
            # MiMo full attention: global block_size 16, but this group's cache uses 32.
            self.assertEqual(LC._block_size(torch.zeros(4, 1, 32, 8), None), 32)
            self.assertEqual(LC._block_size(torch.zeros(4, 2, 16, 8), None), 16)
            self.assertEqual(LC._block_size(torch.zeros(2, 4, 64, 1, 8), None), 64)
            self.assertEqual(LC._block_size(torch.zeros(4, 64, 576), None), 64, "MLA [nb, bs, d]")
            self.assertEqual(LC._block_size(torch.zeros(4, 8), None), 16)
            os.environ["MK_CAPTURE_KV_BLOCK_SIZE"] = "8"
            self.assertEqual(LC._block_size(torch.zeros(4, 1, 32, 8), None), 8)
        finally:
            sys.modules.pop("vllm.config", None)

    def test_explicit_window_and_errors_are_recorded_not_raised(self):
        layer = Layer()
        rec = LC.kv_window_extra(window=100)(layer, (), {}, None)
        self.assertEqual(rec["kv_window"][0]["block_ids"].tolist(), [7, 3, 20])
        self.meta.block_table = None
        self.assertIn("_error", LC.kv_window_extra()(layer, (), {}, None))
        self.assertIn("_error", LC.kv_window_extra()(nn.Linear(2, 2), (), {}, None))


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class WeightsTest(unittest.TestCase):
    def test_dump_and_restore_roundtrip(self):
        src, dst = Layer(), Layer()
        with torch.no_grad():
            src.proj.weight.fill_(3.0)
        src.table = torch.arange(3.0) + 10
        src.packed = torch.arange(6, dtype=torch.uint8) + 1
        with tempfile.TemporaryDirectory() as d:
            p = LC.dump_layer_weights(src, d, rank=2)
            self.assertTrue(p.endswith("layer_weights/rank2.pt"))
            idx = json.load(open(os.path.join(d, "layer_weights", "rank2.json")))
            self.assertIn("proj.weight", idx["params"])
            self.assertIn("packed", idx["attrs"])
            self.assertIn("table", idx["buffers"])
            res = LC.restore_layer_weights(dst, p)
        self.assertEqual({k: res[k] for k in ("missing", "unexpected", "replaced")},
                         {"missing": [], "unexpected": [], "replaced": []})
        self.assertEqual(set(res["seconds"]), {"load", "postprocess", "copy"})
        self.assertTrue(torch.equal(dst.proj.weight, src.proj.weight))
        self.assertTrue(torch.equal(dst.table, src.table))
        self.assertTrue(torch.equal(dst.packed, src.packed))
        self.assertIsInstance(dst.proj.weight, nn.Parameter)

    def test_restore_strict_reports_mismatch(self):
        src = Layer()
        payload = {k: {n: v.cpu() for n, v in d.items()} for k, d in LC.layer_tensors(src).items()}
        del payload["params"]["proj.bias"]
        payload["attrs"]["nosuch.x"] = torch.ones(1)
        with self.assertRaises(KeyError):
            LC.restore_layer_weights(Layer(), payload)
        res = LC.restore_layer_weights(Layer(), payload, strict=False)
        self.assertEqual(res["missing"], ["params:proj.bias"])
        self.assertEqual(res["unexpected"], ["attrs:nosuch.x"])

    def test_deep_tensors_off_the_module_tree(self):
        # Shaped like vLLM's fused MoE: post-processing moves the repacked experts onto
        # quant_method.moe_kernel, a plain framework object, and the kernel keeps references to them.
        Kernel = type("Kernel", (), {"__module__": "vllm.fake.moe"})
        Method = type("Method", (), {"__module__": "vllm.fake.quant"})
        Foreign = type("Foreign", (), {"__module__": "somelib.x"})

        def make():
            m = Layer()
            m.quant_method = Method()
            return m

        def post(layer):
            k = Kernel()
            k.w13 = torch.zeros(4, 2)
            k.tables = [torch.zeros(3), {"perm": torch.zeros(2, dtype=torch.int32)}]
            k.view = (k.w13,)
            layer.quant_method.moe_kernel = k

        src = make()
        post(src)
        k = src.quant_method.moe_kernel
        k.w13 += 7
        k.tables[0] += 1
        k.tables[1]["perm"] += 5
        src.quant_method.other = Foreign()
        src.quant_method.other.t = torch.ones(1)
        src.quant_method.config = Kernel()
        src.quant_method.config.t = torch.ones(1)
        deep = LC.layer_tensors(src)["deep"]
        self.assertEqual(sorted(deep), ["|quant_method.moe_kernel.tables[0]",
                                        "|quant_method.moe_kernel.tables[1]['perm']",
                                        "|quant_method.moe_kernel.w13"])
        with tempfile.TemporaryDirectory() as d:
            p = LC.dump_layer_weights(src, d, rank=0)
            self.assertIn("|quant_method.moe_kernel.w13", json.load(open(p[:-3] + ".json"))["deep"])
            with self.assertRaises(KeyError):
                LC.restore_layer_weights(make(), p)  # no post-processing: the kernel does not exist
            dst = make()
            res = LC.restore_layer_weights(dst, p, postprocess=post)
        self.assertEqual({k: res[k] for k in ("missing", "unexpected", "replaced")},
                         {"missing": [], "unexpected": [], "replaced": []})
        self.assertEqual(set(res["seconds"]), {"load", "postprocess", "copy"})
        dk = dst.quant_method.moe_kernel
        self.assertTrue(torch.equal(dk.w13, k.w13))
        self.assertIs(dk.view[0], dk.w13)  # restored in place: the kernel's references still hold
        self.assertTrue(torch.equal(dk.tables[1]["perm"], k.tables[1]["perm"]))
        self.assertEqual(LC._deep_path("a.b|x.y[0]['k'][-1]"),
                         ("a.b", [("attr", "x"), ("attr", "y"), ("item", 0), ("item", "k"), ("item", -1)]))

    def test_deep_tensors_of_aiter_mxfp4_moe(self):
        # The served MiMo layer (vLLM aiter_triton_mxfp4_bf16): the experts are triton_kernels Tensors set
        # as plain module attributes, and their mx scales sit under quant_method.moe_quant_config.
        TkTensor = type("Tensor", (), {"__module__": "triton_kernels.tensor"})
        Storage = type("Storage", (), {"__module__": "triton_kernels.tensor"})
        Desc = type("FusedMoEQuantDesc", (), {"__module__": "vllm.fake.config"})
        QCfg = type("FusedMoEQuantConfig", (), {"__module__": "vllm.fake.config"})
        Method = type("Mxfp4MoEMethod", (), {"__module__": "vllm.fake.mxfp4"})

        def tk(shape):
            t, s = TkTensor(), Storage()
            s.data = torch.zeros(*shape, dtype=torch.uint8)
            t.storage = s
            return t

        def make():
            m = Layer()
            m.quant_method = Method()
            return m

        def post(layer):
            layer.w13_weight = tk((2, 4, 3))
            qc = QCfg()
            qc._w1 = Desc()
            qc._w1.scale = tk((2, 1, 3))
            layer.quant_method.moe_quant_config = qc

        src = make()
        post(src)
        src.w13_weight.storage.data += 3
        src.quant_method.moe_quant_config._w1.scale.storage.data += 9
        keys = ["|quant_method.moe_quant_config._w1.scale.storage.data", "|w13_weight.storage.data"]
        self.assertEqual(sorted(LC.layer_tensors(src)["deep"]), keys)
        dst = make()
        res = LC.restore_layer_weights(dst, {k: LC.layer_tensors(src)[k] for k in LC.KINDS},
                                       postprocess=post)
        self.assertEqual({k: res[k] for k in ("missing", "unexpected", "replaced")},
                         {"missing": [], "unexpected": [], "replaced": []})
        self.assertEqual(set(res["seconds"]), {"load", "postprocess", "copy"})
        self.assertTrue(torch.equal(dst.w13_weight.storage.data, src.w13_weight.storage.data))
        self.assertTrue(torch.equal(dst.quant_method.moe_quant_config._w1.scale.storage.data,
                                    src.quant_method.moe_quant_config._w1.scale.storage.data))


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class FlushArmTest(unittest.TestCase):
    def test_flush_saves_a_partial_capture_and_arm_gates_warmup(self):
        with tempfile.TemporaryDirectory() as d:
            pkg = os.path.join(d, "fakefw")
            os.makedirs(pkg)
            open(os.path.join(pkg, "__init__.py"), "w").close()
            with open(os.path.join(pkg, "model.py"), "w") as fh:
                fh.write(textwrap.dedent("""
                    import torch
                    from torch import nn

                    class Layer(nn.Module):
                        def __init__(self, i):
                            super().__init__()
                            self.layer_idx = i
                            self.proj = nn.Linear(4, 4)
                            self.packed = torch.arange(4)

                        def forward(self, x):
                            return self.proj(x)
                    """))
            out, arm, flush = (os.path.join(d, n) for n in ("task", "arm", "flush"))
            script = textwrap.dedent(f"""
                import os, sys, time
                sys.path[:0] = [{_SCRIPTS!r}, {d!r}]
                import layer_capture
                layer_capture.install_from_env()
                import torch
                from fakefw.model import Layer
                layers = [Layer(i) for i in range(2)]
                def step():
                    x = torch.randn(1, 4)
                    for l in layers:
                        x = l(x)
                for _ in range(3):
                    step()                      # warmup: not armed
                open({arm!r}, "w").close()
                for _ in range(2):
                    step()
                open({flush!r}, "w").close()
                for _ in range(100):
                    if os.path.exists(os.path.join({out!r}, "reference_io", "rank0.pt")):
                        break
                    time.sleep(0.1)
                print("SAVED_BEFORE_EXIT", os.path.exists(os.path.join({out!r}, "reference_io", "rank0.pt")), flush=True)
                os._exit(0)                     # killed-like exit: atexit never runs
                """)
            env = dict(os.environ, MK_CAPTURE_TARGET="fakefw.model:Layer", MK_CAPTURE_OUT=out,
                       MK_CAPTURE_LAYERS="1", MK_CAPTURE_STEPS="50", MK_CAPTURE_WEIGHTS="1",
                       MK_CAPTURE_FLUSH_FILE=flush, MK_CAPTURE_ARM_FILE=arm, RANK="0")
            p = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])
            self.assertIn("SAVED_BEFORE_EXIT True", p.stdout, p.stderr[-2000:])
            payload = torch.load(os.path.join(out, "reference_io", "rank0.pt"), weights_only=False)
            self.assertEqual(len(payload["steps"]), 2, "only the armed steps")
            w = torch.load(os.path.join(out, "layer_weights", "rank0.pt"), weights_only=False)
            self.assertIn("proj.weight", w["params"])
            self.assertIn("packed", w["attrs"])


class ScaffoldTest(unittest.TestCase):
    def test_vendor_ships_layer_capture_and_pin_covers_layer_weights(self):
        import task_scaffold as TS
        with tempfile.TemporaryDirectory() as d:
            task = TS.vendor(os.path.join(d, "t"), runtime=False)
            self.assertTrue(os.path.exists(os.path.join(task, "layer_capture.py")))
            for sub in ("reference_io", "layer_weights"):
                os.makedirs(os.path.join(task, sub))
                with open(os.path.join(task, sub, "rank0.pt"), "wb") as fh:
                    fh.write(b"x")
            with open(os.path.join(task, "meta.json"), "w") as fh:
                json.dump({"ut_mode": "lite", "input_source": "prefix"}, fh)
            integrity = TS.pin(task)
            self.assertIn("layer_capture.py", integrity)
            self.assertIn("reference_io", integrity)
            self.assertIn("layer_weights", integrity)


class CaptureLayerHelpersTest(unittest.TestCase):
    def test_serve_command_forces_eager_and_keeps_deployed_flags(self):
        cmd = FW.serve_command("/m", 4, 8000, ["--kv-cache-dtype", "fp8", "--enforce-eager",
                                               "--trust-remote-code"], 2048)
        self.assertEqual(cmd[:3], ["vllm", "serve", "/m"])
        self.assertEqual(cmd.count("--enforce-eager"), 1)
        self.assertIn("-O0", cmd)
        self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "2048")
        self.assertIn("fp8", cmd)
        cmd2 = FW.serve_command("/m", 4, 8000, ["--max-model-len=1048576"], 2048)
        self.assertEqual(cmd2.count("--max-model-len"), 0)
        self.assertIn("--max-model-len=1048576", cmd2)
        self.assertNotIn("--language-model-only", cmd2)
        self.assertIn("--language-model-only", FW.serve_command("/m", 4, 8000, [], 2048, text_only=True))
        self.assertNotIn("--language-model-only",
                         FW.serve_command("/m", 4, 8000, ["--limit-mm-per-prompt", "{}"], 2048, text_only=True))

    def test_is_multimodal(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "config.json"), "w") as fh:
                json.dump({"vision_config": {"x": 1}}, fh)
            self.assertTrue(FW.is_multimodal(d))
            with open(os.path.join(d, "config.json"), "w") as fh:
                json.dump({"num_hidden_layers": 2}, fh)
            self.assertFalse(FW.is_multimodal(d))


if __name__ == "__main__":
    unittest.main()
