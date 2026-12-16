"""fw_port decode-probe extras (DESIGN §0 "decode probe"): ``MK_FW_PROBE_DUMP=<dir>`` makes the capture's KV ``extra``
callback (vLLM ``layer_capture.kv_window_extra``, SGLang ``layer_capture_sglang.kv_window_extra``) write
``<dir>/decode_extra.rank<r>.json`` once per process through the shim; unset, the shim is never called. The capture
record is the same either way. fw_probe_decode sets the variable for its scratch capture and merges the files into
``decode.extra``. Fake framework modules and tensors; no torch, no vLLM / SGLang."""

import contextlib
import dataclasses
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import fw_probe_decode as PD  # noqa: E402
import fw_sglang as FS  # noqa: E402
import fw_vllm as FV  # noqa: E402
import layer_capture as LC  # noqa: E402
import layer_capture_sglang as LCS  # noqa: E402
import ut_contract as UC  # noqa: E402


class T:
    """A fake tensor: shape / dtype / stride() / device, and a data_ptr that must never be recorded."""

    def __init__(self, shape, dtype="torch.bfloat16", stride=None):
        self.shape, self.dtype = tuple(shape), dtype
        self._stride = tuple(stride) if stride else tuple(
            int(eval("*".join(map(str, shape[i + 1:])) or "1")) for i in range(len(shape)))
        self.device = "cuda:0"

    def stride(self):
        return self._stride

    def dim(self):
        return len(self.shape)

    def data_ptr(self):
        return 0xDEADBEEF


class Mod:
    def __init__(self, **children):
        self._children = children

    def named_modules(self, prefix=""):
        yield prefix, self
        for n, c in self._children.items():
            yield from c.named_modules(f"{prefix}.{n}" if prefix else n)


class Attn(Mod):
    def __init__(self, name, kv):
        super().__init__()
        self.layer_name, self.kv_cache = name, kv


class VLayer(Mod):
    def forward(self, positions, hidden_states, residual=None):
        raise AssertionError("never called")


@dataclasses.dataclass
class FlashMD:
    seq_lens: object = None
    block_table: object = None
    slot_mapping: object = None


@contextlib.contextmanager
def fake_modules(mods):
    with mock.patch.dict(sys.modules, mods):
        yield


def _mod(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


def vllm_fakes(calls):
    kv = T([128, 2, 16, 8, 64], "torch.uint8")
    attn = Attn("model.layers.3.self_attn.attn", kv)
    layer = VLayer(self_attn=Mod(attn=attn))
    md = FlashMD(T([4], "torch.int32"), T([4, 8], "torch.int32"), T([4], "torch.int64"))
    ctx = types.SimpleNamespace(attn_metadata={attn.layer_name: md}, no_compile_layers={attn.layer_name: attn},
                                slot_mapping={attn.layer_name: T([4], "torch.int64")})

    def get_forward_context():
        calls.append("get_forward_context")
        return ctx

    def get_tp_group():
        calls.append("get_tp_group")
        return types.SimpleNamespace(world_size=4, rank_in_group=1, rank=1, unique_name="tp:0", device_group="dg")
    mods = {"vllm": _mod("vllm"), "vllm.forward_context": _mod("vllm.forward_context",
                                                               get_forward_context=get_forward_context),
            "vllm.distributed": _mod("vllm.distributed", get_tp_group=get_tp_group)}
    return mods, layer


class VllmExtraTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        UC._PROBE_DUMPED.clear()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        UC._PROBE_DUMPED.clear()

    def _call(self, env, mods, layer, args, kwargs):
        ext = LC.kv_window_extra()
        with fake_modules(mods), mock.patch.dict(os.environ, env):
            return ext(layer, args, kwargs, None)

    def test_dump_written_once_with_every_section(self):
        calls = []
        mods, layer = vllm_fakes(calls)
        out = os.path.join(self.tmp, "probe")
        args = (T([4], "torch.int64"), T([4, 4096], stride=[8192, 1]))
        env = {"MK_FW_PROBE_DUMP": out, "RANK": "1"}
        self._call(env, mods, layer, args, {"residual": None})
        self._call(env, mods, layer, (T([8], "torch.int64"), T([8, 4096])), {})   # a second call: not rewritten
        self.assertEqual(sorted(os.listdir(out)), ["decode_extra.rank1.json"])
        rec = json.load(open(os.path.join(out, "decode_extra.rank1.json")))
        self.assertEqual(rec["schema"], UC.PROBE_DUMP_SCHEMA)
        self.assertEqual((rec["shim"], rec["rank"]), ("fw_vllm", 1))
        self.assertEqual(rec["layer"]["forward"], ["self", "positions", "hidden_states", "residual"])
        self.assertTrue(rec["layer"]["class"].endswith(":VLayer"))
        b = rec["layer"]["binding"]
        self.assertEqual(b["positions"], {"tensor": True, "shape": [4], "stride": [1], "dtype": "int64",
                                          "device": "cuda:0"})
        self.assertEqual(b["hidden_states"]["stride"], [8192, 1], "the first call's binding")
        self.assertIsNone(b["residual"])
        name = "model.layers.3.self_attn.attn"
        md = rec["context"]["attn_metadata"][name]
        self.assertTrue(md["class"].endswith(":FlashMD"))
        self.assertEqual(md["fields"], ["seq_lens", "block_table", "slot_mapping"])
        self.assertEqual(rec["context"]["attn_metadata_type"], "dict")
        self.assertEqual(rec["kv"][name]["path"], "self_attn.attn")
        self.assertEqual(rec["kv"][name]["kv_cache"]["shape"], [128, 2, 16, 8, 64])
        self.assertEqual(rec["kv"][name]["kv_cache"]["stride"], [16384, 8192, 512, 64, 1])
        self.assertEqual(rec["kv"][name]["kv_cache"]["dtype"], "uint8")
        self.assertEqual({k: rec["tp"][k] for k in ("world_size", "rank_in_group", "rank", "unique_name")},
                         {"world_size": 4, "rank_in_group": 1, "rank": 1, "unique_name": "tp:0"})
        self.assertIn("device_group_backend" if "device_group_backend" in rec["tp"] else "device_group_backend_error",
                      rec["tp"])
        self.assertNotIn(str(0xDEADBEEF), json.dumps(rec), "no data_ptr")

    def test_unset_makes_no_call_and_the_record_is_the_same(self):
        calls = []
        mods, layer = vllm_fakes(calls)
        args = (T([4], "torch.int64"), T([4, 16]))
        env = {k: v for k, v in os.environ.items() if k != "MK_FW_PROBE_DUMP"}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(LC, "_probe_dump") as pd, \
                mock.patch.object(LC, "_fw_vllm") as shim:
            rec_off = LC.kv_window_extra()
            with fake_modules(mods):
                off = rec_off(layer, args, {}, None)
        pd.assert_not_called()
        shim.assert_not_called()
        n_off = len(calls)
        on = self._call({"MK_FW_PROBE_DUMP": os.path.join(self.tmp, "p")}, mods, layer, args, {})
        self.assertEqual(off, on, "the capture record does not depend on the probe dump")
        self.assertGreater(len(calls), n_off, "set: the dump read the forward context / TP group")

    def test_failing_sections_are_recorded_not_raised(self):
        layer = VLayer()

        def boom():
            raise RuntimeError("no forward context")
        mods = {"vllm": _mod("vllm"), "vllm.forward_context": _mod("vllm.forward_context", get_forward_context=boom),
                "vllm.distributed": None}
        out = os.path.join(self.tmp, "probe")
        self._call({"MK_FW_PROBE_DUMP": out, "RANK": "0"}, mods, layer, ("not a tensor",), {"bogus": 1})
        rec = json.load(open(os.path.join(out, "decode_extra.rank0.json")))
        self.assertIn("no forward context", rec["context"]["error"])
        self.assertIn("error", rec["kv"])
        self.assertIn("error", rec["tp"])
        self.assertIn("TypeError", rec["layer"]["binding"]["error"], "an unbindable call is recorded as such")
        self.assertEqual(rec["layer"]["forward"], ["self", "positions", "hidden_states", "residual"])

    def test_shim_failure_never_reaches_the_capture(self):
        with mock.patch.object(LC, "_fw_vllm", side_effect=ImportError("no fw_vllm.py")), \
                mock.patch.dict(os.environ, {"MK_FW_PROBE_DUMP": self.tmp}):
            LC._probe_dump(VLayer(), (), {})        # swallowed

    def test_metadata_list_and_plain_object(self):
        calls = []
        mods, layer = vllm_fakes(calls)
        ctx = mods["vllm.forward_context"].get_forward_context()
        ctx.attn_metadata = [{"a": FlashMD()}, {"a": FlashMD()}]
        with fake_modules(mods):
            got = FV.probe_context()
        self.assertEqual(len(got["attn_metadata"]), 2)
        self.assertEqual(got["attn_metadata"][0]["a"]["fields"], ["seq_lens", "block_table", "slot_mapping"])
        ctx.attn_metadata = types.SimpleNamespace(x=1, y=2)
        with fake_modules(mods):
            self.assertEqual(FV.probe_context()["attn_metadata"]["fields"], ["x", "y"])


class SAttn(Mod):
    def __init__(self, lid):
        super().__init__()
        self.layer_id, self.tp_k_head_num, self.qk_head_dim = lid, 1, 576


class SLayer(Mod):
    def forward(self, positions, hidden_states, forward_batch):
        raise AssertionError("never called")


@dataclasses.dataclass
class ForwardBatch:
    forward_mode: object = None
    batch_size: int = 0
    seq_lens: object = None
    residual_stream: object = None


class ResidualStream:
    pass


def sglang_fakes(calls):
    k, v = T([4096, 1, 576], "torch.uint8"), T([4096, 1, 512], "torch.uint8")
    pool = types.SimpleNamespace(get_key_buffer=lambda lid: k, get_value_buffer=lambda lid: v,
                                 layers_mapping={7: (7, False)})
    r2t = types.SimpleNamespace(req_to_token=T([257, 4096], "torch.int32"))

    def get_pool():
        calls.append("get_token_to_kv_pool")
        return pool
    F = _mod("sglang.srt.model_executor.forward_context", get_token_to_kv_pool=get_pool,
             get_req_to_token_pool=lambda: r2t)
    tp = types.SimpleNamespace(world_size=8, rank_in_group=3, rank=3, unique_name="tp:0", device_group="dg")
    mods = {"sglang": _mod("sglang"), "sglang.srt": _mod("sglang.srt"),
            "sglang.srt.model_executor": _mod("sglang.srt.model_executor", forward_context=F),
            "sglang.srt.model_executor.forward_context": F,
            "sglang.srt.distributed": _mod("sglang.srt.distributed", get_tp_group=lambda: tp)}
    fb = ForwardBatch(forward_mode=types.SimpleNamespace(name="DECODE"), batch_size=2, seq_lens=T([2], "torch.int64"),
                      residual_stream=ResidualStream())
    return mods, SLayer(self_attn=Mod(attn=SAttn(7))), fb


class SglangExtraTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        UC._PROBE_DUMPED.clear()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        UC._PROBE_DUMPED.clear()

    def test_dump_written_once_with_every_section(self):
        calls = []
        mods, layer, fb = sglang_fakes(calls)
        out = os.path.join(self.tmp, "probe")
        ext = LCS.kv_window_extra()
        args = (T([2], "torch.int64"), "owed-output", fb)
        with fake_modules(mods), mock.patch.dict(os.environ, {"MK_FW_PROBE_DUMP": out, "RANK": "3"}):
            ext(layer, args, {}, None)
            ext(layer, args, {}, None)
        self.assertEqual(os.listdir(out), ["decode_extra.rank3.json"])
        rec = json.load(open(os.path.join(out, "decode_extra.rank3.json")))
        self.assertEqual((rec["shim"], rec["rank"]), ("fw_sglang", 3))
        self.assertEqual(rec["layer"]["forward"], ["self", "positions", "hidden_states", "forward_batch"])
        self.assertEqual(rec["layer"]["binding"]["hidden_states"], "owed-output")
        self.assertTrue(rec["layer"]["binding"]["forward_batch"]["type"].endswith(":ForwardBatch"))
        f = rec["forward_batch"]
        self.assertEqual(f["fields"], ["forward_mode", "batch_size", "seq_lens", "residual_stream"])
        self.assertEqual(f["forward_mode"], "DECODE")
        self.assertTrue(f["residual_stream"].endswith(":ResidualStream"))
        self.assertEqual(rec["req_to_token"]["req_to_token"]["shape"], [257, 4096])
        self.assertEqual(rec["req_to_token"]["req_to_token"]["stride"], [4096, 1])
        self.assertEqual(rec["req_to_token"]["req_to_token"]["dtype"], "int32")
        kv = rec["kv"]
        self.assertEqual((kv["attn_module"], kv["layer_id"]), ("self_attn.attn", 7))
        self.assertEqual((kv["k_buffer"]["shape"], kv["k_buffer"]["stride"]), ([4096, 1, 576], [576, 576, 1]))
        self.assertEqual(kv["v_buffer"]["shape"], [4096, 1, 512])
        self.assertEqual(rec["tp"]["world_size"], 8)
        self.assertNotIn(str(0xDEADBEEF), json.dumps(rec))

    def test_unset_makes_no_call(self):
        calls = []
        mods, layer, fb = sglang_fakes(calls)
        env = {k: v for k, v in os.environ.items() if k != "MK_FW_PROBE_DUMP"}
        with fake_modules(mods), mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(LCS, "_probe_dump") as pd, mock.patch.object(LCS, "_shim") as shim:
            off = LCS.kv_window_extra()(layer, (T([2]), "h", fb), {}, None)
        pd.assert_not_called()
        shim.assert_not_called()
        UC._PROBE_DUMPED.clear()
        with fake_modules(mods), mock.patch.dict(os.environ, {"MK_FW_PROBE_DUMP": self.tmp}):
            on = LCS.kv_window_extra()(layer, (T([2]), "h", fb), {}, None)
        self.assertEqual(off, on, "the capture record does not depend on the probe dump")
        self.assertTrue(os.listdir(self.tmp))

    def test_failures_are_recorded(self):
        out = os.path.join(self.tmp, "probe")
        with fake_modules({"sglang.srt.model_executor": None, "sglang.srt.distributed": None}):
            p = FS.dump_decode_extra(SLayer(), (), {}, fb=None, find_attention=LCS.find_attention, out_dir=out)
        rec = json.load(open(p))
        for s in ("req_to_token", "kv", "tp"):
            self.assertIn("error", rec[s], s)
        self.assertEqual(rec["forward_batch"]["fields"], [])


class ProbeRankWithoutEnvTest(unittest.TestCase):
    """Review fix: vllm serve / SGLang TP workers set no RANK; the dump takes the rank the capture uses
    (layer_capture._rank: env, else torch.distributed), so TP ranks write distinct files."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        UC._PROBE_DUMPED.clear()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        UC._PROBE_DUMPED.clear()

    @staticmethod
    def _dist(rank):
        d = _mod("torch.distributed", is_available=lambda: True, is_initialized=lambda: True,
                 get_rank=lambda: rank)
        return {"torch": _mod("torch", distributed=d), "torch.distributed": d}

    def _no_rank_env(self):
        return {k: v for k, v in os.environ.items() if k not in ("RANK", "LOCAL_RANK", "SLURM_PROCID")}

    def test_vllm_two_dist_ranks_two_files(self):
        out = os.path.join(self.tmp, "probe")
        for rank in (0, 1):
            UC._PROBE_DUMPED.clear()                  # a separate worker process
            calls = []
            mods, layer = vllm_fakes(calls)
            mods.update(self._dist(rank))
            env = dict(self._no_rank_env(), MK_FW_PROBE_DUMP=out)
            with fake_modules(mods), mock.patch.dict(os.environ, env, clear=True):
                LC.kv_window_extra()(layer, (T([4], "torch.int64"), T([4, 16])), {}, None)
        self.assertEqual(sorted(os.listdir(out)), ["decode_extra.rank0.json", "decode_extra.rank1.json"])
        for rank in (0, 1):
            rec = json.load(open(os.path.join(out, f"decode_extra.rank{rank}.json")))
            self.assertEqual(rec["rank"], rank)

    def test_sglang_two_dist_ranks_two_files(self):
        out = os.path.join(self.tmp, "probe")
        for rank in (0, 1):
            UC._PROBE_DUMPED.clear()
            calls = []
            mods, layer, fb = sglang_fakes(calls)
            mods.update(self._dist(rank))
            env = dict(self._no_rank_env(), MK_FW_PROBE_DUMP=out)
            with fake_modules(mods), mock.patch.dict(os.environ, env, clear=True):
                LCS.kv_window_extra()(layer, (T([2], "torch.int64"), "h", fb), {}, None)
        self.assertEqual(sorted(os.listdir(out)), ["decode_extra.rank0.json", "decode_extra.rank1.json"])
        self.assertEqual(json.load(open(os.path.join(out, "decode_extra.rank1.json")))["rank"], 1)

    def test_ut_contract_fallback_without_explicit_rank(self):
        env = self._no_rank_env()
        with fake_modules(self._dist(5)), mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(UC.probe_rank(), 5)
            p = UC.dump_decode_extra("x", VLayer(), (), {}, {}, out_dir=self.tmp)
        self.assertTrue(p.endswith("decode_extra.rank5.json"))
        with mock.patch.dict(os.environ, {"LOCAL_RANK": "2"}):
            if "RANK" not in os.environ:
                self.assertEqual(UC.probe_rank(), "2")


class ProbeDecodeMergeTest(unittest.TestCase):
    def test_capture_runs_with_the_dump_dir_and_compose_merges(self):
        d = tempfile.mkdtemp()
        try:
            task = os.path.join(d, "eval", "layers", "M_k_tp2_task")
            os.makedirs(task)
            open(os.path.join(task, "freeze_spec.json"), "w").write("{}")
            scratch = PD.scratch_dir(task)
            seen = {}

            def fake_run(cmd, cwd=None, env=None, **kw):
                seen["env"] = env.get("MK_FW_PROBE_DUMP")
                for r in (0, 1):
                    UC._PROBE_DUMPED.clear()
                    UC.dump_decode_extra("fw_vllm", VLayer(), (T([1]),), {}, {}, out_dir=seen["env"], rank=r)
                sp = os.path.join(cwd, "freeze_status.json")
                st = json.load(open(sp)) if os.path.exists(sp) else {}
                st.update({cmd[i + 1]: {"ok": True} for i, x in enumerate(cmd) if x == "--only"})
                json.dump(st, open(sp, "w"))
                return types.SimpleNamespace(returncode=0)
            with mock.patch.object(PD.subprocess, "run", fake_run):
                ok, detail, log = PD.run_capture(task, scratch)
            self.assertTrue(ok, detail)
            self.assertEqual(seen["env"], os.path.join(scratch, "probe"))
            dec = PD.compose(scratch)
            self.assertEqual(sorted(dec["extra"]), ["rank0", "rank1"])
            self.assertEqual(dec["extra"]["rank1"]["layer"]["binding"]["positions"]["shape"], [1])
            self.assertEqual(PD.compose(task)["extra"], {}, "no dump: an empty extra")
            self.assertEqual(UC.read_decode_extras(os.path.join(scratch, "probe")), dec["extra"])
        finally:
            UC._PROBE_DUMPED.clear()
            shutil.rmtree(d)

    def _fake_task(self, d):
        task = os.path.join(d, "eval", "layers", "M_k_tp2_task")
        os.makedirs(task)
        open(os.path.join(task, "freeze_spec.json"), "w").write("{}")
        return task, PD.scratch_dir(task)

    def test_generate_runs_only_when_the_capture_wrote_no_layer_facts(self):
        for writes_facts in (True, False):
            d = tempfile.mkdtemp()
            try:
                task, scratch = self._fake_task(d)
                calls = []

                def fake_run(cmd, cwd=None, env=None, **kw):
                    only = [cmd[i + 1] for i, x in enumerate(cmd) if x == "--only"]
                    calls.append(only)
                    st = json.load(open(os.path.join(cwd, "freeze_status.json"))) if os.path.exists(
                        os.path.join(cwd, "freeze_status.json")) else {}
                    st.update({s: {"ok": True} for s in only})
                    json.dump(st, open(os.path.join(cwd, "freeze_status.json"), "w"))
                    if writes_facts or "generate" in only:
                        os.makedirs(os.path.join(cwd, "facts"), exist_ok=True)
                        os.makedirs(os.path.join(cwd, "layer_weights"), exist_ok=True)
                        json.dump({"layer": "L"}, open(os.path.join(cwd, "facts", "layer.json"), "w"))
                        json.dump({}, open(os.path.join(cwd, "layer_weights", "rank0.json"), "w"))
                    return types.SimpleNamespace(returncode=0)
                with mock.patch.object(PD.subprocess, "run", fake_run):
                    ok, detail, _log = PD.run_capture(task, scratch)
                self.assertTrue(ok, detail)
                want = [["scaffold", "capture"]] + ([] if writes_facts else [["generate"]])
                self.assertEqual(calls, want)
                self.assertTrue(PD.compose(scratch)["ok"])
            finally:
                shutil.rmtree(d)

    def test_a_failing_generate_is_reported(self):
        d = tempfile.mkdtemp()
        try:
            task, scratch = self._fake_task(d)

            def fake_run(cmd, cwd=None, env=None, **kw):
                only = [cmd[i + 1] for i, x in enumerate(cmd) if x == "--only"]
                p = os.path.join(cwd, "freeze_status.json")
                st = json.load(open(p)) if os.path.exists(p) else {}
                st.update({s: ({"ok": False, "detail": "boom"} if s == "generate" else {"ok": True}) for s in only})
                json.dump(st, open(p, "w"))
                return types.SimpleNamespace(returncode=1 if "generate" in only else 0)
            with mock.patch.object(PD.subprocess, "run", fake_run):
                ok, detail, _log = PD.run_capture(task, scratch)
            self.assertFalse(ok)
            self.assertIn("generate: boom", detail)
        finally:
            shutil.rmtree(d)

    def test_describe_never_records_addresses(self):
        self.assertEqual(UC.describe([T([2, 3])])["items"][0]["stride"], [3, 1])
        self.assertEqual(UC.describe({"a": 1, "b": None}), {"type": "dict", "items": {"a": 1, "b": None}, "len": 2})
        self.assertEqual(UC.describe(object()), {"type": "builtins:object"})


if __name__ == "__main__":
    unittest.main()
