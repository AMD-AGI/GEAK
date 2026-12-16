"""CPU tests (T6b b1-b3): replay of a decoder layer with several KV caches.

The fake layer owns three cache modules registered by prefix in its config's ``static_forward_context``
(no ``layer_name``), each with a REAL vLLM spec class: a compressed cache (MLAAttentionSpec, 8-token
blocks of 2 entries x 4 tokens, packed uint8 records), a sliding-window bf16 cache (SlidingWindowMLASpec,
block 4, window 6) and an fp32 state cache (block 2, window 4). Its constructor takes extras the parent
model supplies (a buffer, side streams, a flag). The fake metadata builder keeps a PERSISTENT buffer the
layer reads (as the DSv4 ROCm builders do), so metadata built for another case is visible.

Covered: constructor extras from ctor.json (b1); registry discovery, one real AttentionGroup + builder
per cache, compact caches through vLLM's create_kv_cache_views + the module's bind_kv_cache (b1);
per-cache block tables / token slots / seeds, CommonAttentionMetadata checked against its dataclass
fields, metadata built per call and once before a graph capture, runs of consecutive steps across
block changes (b2); per-cache KV-write check in each cache's format, skip_kv_write restoring every
cache, per-cache skip_kv_write@<name> (b3); single-cache paths unchanged (identity guards).
"""

import contextlib
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

_SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
sys.path.insert(0, _SCRIPTS)
# the single-cache control sources as the pre-T6b verify_freeze rendered them (identity guard)
_GOLDEN_CONTROLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures",
                                "single_cache_controls_pre_t6b.json")
# GEAK's upstream harness: <GEAK>/e2e_workflow/scripts (_SCRIPTS is <GEAK>/kernel_workflow/layer/scripts)
_HARNESS_LIB = [os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(_SCRIPTS))), "e2e_workflow", "scripts",
                             "harness_lib.py")]

try:
    import torch
    from torch import nn
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

try:
    from vllm.v1.kv_cache_interface import MLAAttentionSpec, SlidingWindowMLASpec, KVCacheLayout
    from vllm.v1.attention.backend import MultipleOf, CommonAttentionMetadata
    from vllm.v1.worker.utils import AttentionGroup  # noqa: F401
    HAVE_VLLM = HAVE_TORCH
except Exception:
    HAVE_VLLM = False


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_mp(name):
    """mp_harness drops its own directory from sys.path on import: keep the path for the other tests."""
    saved = list(sys.path)
    try:
        return _load(name, os.path.join(_SCRIPTS, "mp_harness.py"))
    finally:
        sys.path[:] = saved


def _harness_lib():
    for p in _HARNESS_LIB:
        if os.path.isfile(p):
            return _load("_t6b_harness_lib", p)
    raise AssertionError(f"GEAK's upstream harness_lib.py not found at {_HARNESS_LIB}")


P = "model.layers.3"
N_C, N_S, N_T = P + ".attn", P + ".attn.swa", P + ".attn.state"
NAMES = [N_C, N_S, N_T]

if HAVE_VLLM:
    import cases_vllm as CV
    import layer_capture as LC

    SPEC_C = MLAAttentionSpec(block_size=8, num_kv_heads=1, head_size=6, dtype=torch.uint8, tokens_per_state=4,
                              cache_dtype_str="fp8_ds_mla", state_content_bytes=6)
    SPEC_S = SlidingWindowMLASpec(block_size=4, num_kv_heads=1, head_size=2, dtype=torch.bfloat16, sliding_window=6)
    SPEC_T = SlidingWindowMLASpec(block_size=2, num_kv_heads=1, head_size=3, dtype=torch.float32, sliding_window=4)
    SPECS = {N_C: SPEC_C, N_S: SPEC_S, N_T: SPEC_T}
    # (block_size tokens, tokens_per_entry, window, page shape, dtype) per cache
    GEO = {N_C: (8, 4, None, [2, 6], torch.uint8), N_S: (4, 1, 6, [4, 2], torch.bfloat16),
           N_T: (2, 1, 4, [2, 3], torch.float32)}

    class _Builder:
        """A metadata builder with a persistent buffer its metadata points to (rewritten by every build)."""
        requires_block_table_width = False
        LOG = []

        def __init__(self, spec, names, cfg, device, **kw):
            self.spec, self.names = spec, names
            self.buf = torch.zeros(8, dtype=torch.int32)

        def _md(self, cm, graph):
            _Builder.LOG.append((self.names[0], "graph" if graph else "eager"))
            self.buf[:cm.num_reqs].copy_(cm.seq_lens)
            return types.SimpleNamespace(slot_mapping=cm.slot_mapping, block_table=cm.block_table_tensor,
                                         seq_lens=cm.seq_lens, buf=self.buf, positions=cm.positions,
                                         upper=cm.seq_lens_cpu_upper_bound, graph=graph, cm=cm)

        def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
            return self._md(common_attn_metadata, False)

        def build_for_cudagraph_capture(self, common_attn_metadata):
            return self._md(common_attn_metadata, True)

    class _Backend:
        @staticmethod
        def get_builder_cls():
            return _Builder

        @staticmethod
        def get_supported_kernel_block_sizes(spec=None):
            return [MultipleOf(1)]

        @staticmethod
        def supported_kv_cache_layouts():
            return None

        @classmethod
        def full_cls_name(cls):
            return "fake._Backend"

    class _Cache(nn.Module):
        def __init__(self, prefix, spec, cfg):
            super().__init__()
            self.prefix, self._spec = prefix, spec
            self.kv_cache = torch.tensor([])
            cfg.compilation_config.static_forward_context[prefix] = self

        def get_kv_cache_spec(self, vllm_config):
            return self._spec

        def get_attn_backend(self):
            return _Backend

        def bind_kv_cache(self, kv_cache):
            self.kv_cache = kv_cache.squeeze(1)   # [B, H=1, N, C] -> [B, N, C], as the DSv4 cache modules

    class _FC:
        """vllm.forward_context fake: the current context (attn_metadata, slot_mapping, no_compile_layers)."""
        ctx = None
        seen = []

    @contextlib.contextmanager
    def _set_fc(attn_metadata, vllm_config, num_tokens=None, slot_mapping=None, **kw):
        prev = _FC.ctx
        _FC.ctx = types.SimpleNamespace(attn_metadata=attn_metadata, slot_mapping=slot_mapping, num_tokens=num_tokens,
                                        no_compile_layers=vllm_config.compilation_config.static_forward_context)
        _FC.seen.append(_FC.ctx)
        try:
            yield
        finally:
            _FC.ctx = prev

    class _Layer(nn.Module):
        """Writes its token into every cache (the compressed one at group ends), reads every cache's window."""
        SKIP = ()

        def __init__(self, vllm_config, prefix, topk_buf=None, streams=None, flag=False):
            super().__init__()
            self.w = nn.Parameter(torch.ones(4))
            self.topk_buf, self.streams, self.flag = topk_buf, streams, flag
            self.attn = _Cache(prefix + ".attn", SPEC_C, vllm_config)
            self.attn.swa = _Cache(prefix + ".attn.swa", SPEC_S, vllm_config)
            self.attn.state = _Cache(prefix + ".attn.state", SPEC_T, vllm_config)

        def forward(self, x, positions):
            ctx = _FC.ctx
            if ctx.attn_metadata is None:   # the worker's profile run: no metadata, no cache touched (as vLLM's)
                self.profiled = getattr(self, "profiled", 0) + 1
                return x.float() * self.w
            pos = int(positions.reshape(-1)[0])
            L = pos + 1
            out = x.float() * self.w
            for name, m in ((N_C, self.attn), (N_S, self.attn.swa), (N_T, self.attn.state)):
                md = ctx.attn_metadata[name]
                if int(md.buf[0]) != L:
                    raise AssertionError(f"{name}: stale metadata buffer {int(md.buf[0])} != seq_len {L}")
                kvc, bt = m.kv_cache, md.block_table
                bs, tpe, win, _, _ = GEO[name]
                slot = int(md.slot_mapping[0])
                if name not in self.SKIP:
                    if name == N_C:
                        if (pos + 1) % tpe == 0:
                            kvc[slot // bs, (slot % bs) // tpe] = (torch.cat([x[0].float().abs() * 10, x[0, :2].float()])
                                                                  + pos).clamp(0, 255).to(torch.uint8)
                    elif name == N_S:
                        kvc[slot // bs, slot % bs] = (x[0, :2].float() * (pos + 1)).to(kvc.dtype)
                    else:
                        kvc[slot // bs, slot % bs] = x[0, :3].float() + pos
                lo = max(0, L - win) if win else 0
                if name == N_C:
                    for g in range(L // tpe):
                        p0 = g * tpe
                        out = out + 1e-3 * kvc[int(bt[0, p0 // bs]), (p0 % bs) // tpe].float().sum()
                else:
                    for p in range(lo, L):
                        out = out + kvc[int(bt[0, p // bs]), p % bs].float().sum()
            return out

    def _cfg():
        cc = types.SimpleNamespace(kv_cache_layout="LBNHC", get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC)
        return types.SimpleNamespace(compilation_config=types.SimpleNamespace(static_forward_context={}),
                                     cache_config=cc,
                                     scheduler_config=types.SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=64),
                                     model_config=types.SimpleNamespace(max_model_len=256),
                                     parallel_config=types.SimpleNamespace(decode_context_parallel_size=1))

    def _page(name, b):
        bs, tpe, win, shape, dt = GEO[name]
        g = torch.Generator().manual_seed(1000 * NAMES.index(name) + b)
        if dt == torch.uint8:
            return torch.randint(0, 200, shape, generator=g).to(torch.uint8)
        return torch.randn(shape, generator=g).to(dt)

    def _record(name, L):
        bs, tpe, win, shape, dt = GEO[name]
        b0, b1 = (max(0, L - win) if win else 0) // bs, (L - 1) // bs
        ids = torch.arange(b0, b1 + 1) + 50
        pos = L - 1
        slot = (pos // bs + 50) * bs + pos % bs
        if tpe > 1:
            slot = (pos // bs + 50) * (bs // tpe) + (pos % bs) // tpe if (pos + 1) % tpe == 0 else -1
        return {"key": name, "path": name[len(P) + 1:], "layer_name": name, "block_size": bs,
                "entries_per_block": bs // tpe, "tokens_per_entry": tpe, "window": win, "kv_block_dim": 0,
                "kv_cache_shape": [64] + shape, "kv_cache_dtype": str(dt), "slot_unit": "entry",
                "slot_mapping": torch.tensor([slot]),
                "kv_window": [{"seq_len": L, "first_block": b0, "block_ids": ids,
                               "pages": torch.stack([_page(name, b) for b in range(b0, b1 + 1)])}]}

    def _step(L, multi=True):
        g = torch.Generator().manual_seed(L)
        x = torch.randn(1, 4, generator=g)
        ex = {"kv_caches": [_record(n, L) for n in NAMES], "seq_lens": torch.tensor([L], dtype=torch.int32),
              "seq_lens_source": N_S}
        return {"args": [x, torch.tensor([L - 1])], "kwargs": {}, "out": x * 2, "extra": ex}

    LENS = [21, 22, 23, 24, 25, 26]   # crosses state blocks (2), swa blocks (4) and a compressed group end

    def _write_task(task, lens=LENS):
        os.makedirs(os.path.join(task, "reference_io"))
        torch.save({"steps": [_step(L) for L in lens], "layer_index": 3}, os.path.join(task, "reference_io", "rank0.pt"))
        with open(os.path.join(task, "layer_capture.py"), "w") as fh:
            fh.write("import importlib.util as _u\n"
                     f"_s = _u.spec_from_file_location('_mk_real_lc', {os.path.join(_SCRIPTS, 'layer_capture.py')!r})\n"
                     "_m = _u.module_from_spec(_s)\n_s.loader.exec_module(_m)\n"
                     "globals().update({k: v for k, v in vars(_m).items() if not k.startswith('__')})\n\n\n"
                     "def vllm_postprocess(layer):\n    return None\n")
        lay = _Layer(_cfg(), P, topk_buf=torch.zeros(3, 2, dtype=torch.int32), streams=[_Stream(), _Stream()], flag=True)
        rec = LC.record_ctor_extras(_Layer.__init__, lay, (_cfg(), P),
                                    {"topk_buf": lay.topk_buf, "streams": lay.streams, "flag": True})
        with torch.no_grad():
            lay.w.mul_(1.5)
        LC.dump_layer_weights(lay, task, rank=0, ctor=rec)
        _lite_stubs(task)

    def _lite_stubs(task):
        """A UT-lite prefix task's meta, and stand-ins for its vendored generator: synth_ref's cached live reference
        is reference_io/rank{r}.pt and prefix_live's checkpoint payload / constructor record are
        layer_weights/rank0.pt / ctor.json (the fixture above), so LayerEnv.build runs its kept path on CPU."""
        with open(os.path.join(task, "meta.json"), "w") as fh:
            json.dump({"ut_mode": "lite", "input_source": "prefix"}, fh)
        with open(os.path.join(task, "synth_ref.py"), "w") as fh:
            fh.write("import importlib.util as _u\nimport os\nimport torch\n"
                     f"_s = _u.spec_from_file_location('_mk_real_sr', {os.path.join(_SCRIPTS, 'synth_ref.py')!r})\n"
                     "_m = _u.module_from_spec(_s)\n_s.loader.exec_module(_m)\n"
                     "globals().update({k: v for k, v in vars(_m).items() if not k.startswith('__')})\n\n\n"
                     "def input_source(task):\n    return 'prefix'\n\n\n"
                     "def load_for(task, meta, rank):\n"
                     "    return torch.load(os.path.join(task, 'reference_io', f'rank{rank}.pt'), map_location='cpu',\n"
                     "                      weights_only=False), False\n")
        with open(os.path.join(task, "prefix_live.py"), "w") as fh:
            fh.write("import json\nimport os\n\n\ndef weights_for(meta, device, task=None):\n"
                     "    d = os.path.join(task, 'layer_weights')\n"
                     "    c = os.path.join(d, 'ctor.json')\n"
                     "    ctor = json.load(open(c)) if os.path.isfile(c) else None\n"
                     "    return os.path.join(d, 'rank0.pt'), ctor, None, {'index': None}\n")

    class _Stream:
        def __init__(self, *a, **kw):
            pass

        def wait_stream(self, s):
            pass

        def synchronize(self):
            pass

    @contextlib.contextmanager
    def _fake_vllm(cfg):
        dist = types.ModuleType("vllm.distributed")
        dist.init_distributed_environment = lambda **kw: None
        dist.initialize_model_parallel = lambda **kw: None
        dist.model_parallel_is_initialized = lambda: True
        dist.set_custom_all_reduce = lambda v: None
        vc = types.ModuleType("vllm.config")
        vc.set_current_vllm_config = lambda c: contextlib.nullcontext()
        ea = types.ModuleType("vllm.engine.arg_utils")

        class EngineArgs:
            def __init__(self, **kw):
                pass

            def create_engine_config(self):
                return cfg
        ea.EngineArgs = EngineArgs
        au = types.ModuleType("vllm.v1.worker.gpu.attn_utils")
        au.get_kv_cache_spec = lambda c: {n: m.get_kv_cache_spec(c) for n, m in
                                          c.compilation_config.static_forward_context.items()}
        fc = types.ModuleType("vllm.forward_context")
        fc.set_forward_context = _set_fc
        fc.get_forward_context = lambda: _FC.ctx
        fc.is_forward_context_available = lambda: _FC.ctx is not None
        mods = {"vllm.distributed": dist, "vllm.config": vc, "vllm.engine.arg_utils": ea, "vllm.ir": None,
                "vllm.model_executor.determinism.batch_invariant": None, "vllm.v1.worker.workspace": None,
                "vllm.v1.worker.gpu.attn_utils": au, "vllm.forward_context": fc}
        with mock.patch.dict(sys.modules, mods), mock.patch.dict(os.environ, {"MASTER_ADDR": "x", "MASTER_PORT": "1"}), \
                mock.patch.object(torch.cuda, "Stream", _Stream, create=True):
            yield

    def _env(task, cfg=None):
        cfg = cfg or _cfg()
        with _fake_vllm(cfg):
            return CV.LayerEnv.build(task, {"model_path": "m"}, 0, 1, _Layer, prefix=P, engine={},
                                     default_dtype=None, device="cpu"), cfg

    def _cases(env, **kw):
        dc = CV.DecoderCases(env.task, target="x:y", prefix=P, contexts=[21], widths=[1], **kw)
        dc.env = env
        return dc


@unittest.skipUnless(HAVE_VLLM, "needs torch + vllm (CPU)")
class CtorExtrasTest(unittest.TestCase):
    def test_tensor_streams_literals(self):
        ctor = {"extras": {"buf": {"shape": [4, 2], "dtype": "int32", "share_id": 0},
                           "alias": {"shape": [4, 2], "dtype": "int32", "share_id": 0},
                           "streams": {"streams": 3}, "flag": False, "name": "x", "ids": [1, 2], "none": None}}
        made = []
        kw = CV.ctor_kwargs(ctor, torch, "cpu", stream=lambda: made.append(1) or object())
        self.assertEqual((tuple(kw["buf"].shape), kw["buf"].dtype), ((4, 2), torch.int32))
        self.assertIs(kw["buf"], kw["alias"])          # one allocation per share id
        self.assertEqual(len(kw["streams"]), 3)
        self.assertEqual(len(made), 3)
        self.assertEqual((kw["flag"], kw["name"], kw["ids"], kw["none"]), (False, "x", [1, 2], None))

    def test_unsupported_and_errors(self):
        with self.assertRaises(NotImplementedError) as cm:
            CV.ctor_kwargs({"extras": {"obj": {"unsupported": "Foo"}}}, torch, "cpu")
        self.assertIn("obj", str(cm.exception))
        with self.assertRaises(RuntimeError):
            CV.ctor_kwargs({"extras": {"_error": "boom"}}, torch, "cpu")
        with self.assertRaises(ValueError):
            CV.ctor_kwargs({"extras": {"a": {"shape": [2], "dtype": "int32", "share_id": 0},
                                       "b": {"shape": [3], "dtype": "int32", "share_id": 0}}}, torch, "cpu")
        with self.assertRaises(ValueError):
            CV.ctor_kwargs({"extras": {"a": {"shape": [2], "dtype": "nonsense", "share_id": 0}}}, torch, "cpu")


@unittest.skipUnless(HAVE_VLLM, "needs torch + vllm (CPU)")
class PlanTest(unittest.TestCase):
    def test_plan_run_crosses_blocks(self):
        # state cache: block 2, window 4; steps at seq_len 21..26
        wins = [_record(N_T, L)["kv_window"] for L in LENS]
        n_blocks, scratch, rows, n_logical = CV.plan_run(wins, 2)
        self.assertEqual(rows, [(8, 12, 0)])      # first step's window start .. last step's token block
        self.assertEqual((n_blocks, scratch, n_logical), (6, 5, 13))
        slots = [CV.token_slots(rows, [L], 2)[0] for L in LENS]
        ref = [((L - 1) // 2 - 8) * 2 + (L - 1) % 2 for L in LENS]   # worker formula on the compact table
        self.assertEqual(slots, ref)

    def test_token_slots_pad_and_range(self):
        self.assertEqual(CV.token_slots([(0, 3, 10)], [9], 4, uses_slot_mapping=False), [CV.PAD_SLOT_ID])
        self.assertEqual(CV.token_slots([(2, 3, 10)], [13], 4), [(10 + 3 - 2) * 4 + 0])
        with self.assertRaises(ValueError):
            CV.token_slots([(2, 3, 10)], [30], 4)

    def test_plan_run_rejects_backwards_window(self):
        a, b = _record(N_S, 22)["kv_window"], _record(N_S, 21)["kv_window"]
        with self.assertRaises(ValueError):
            CV.plan_run([a, b], 4)

    def test_fresh_len(self):
        geoms = [{"block_size": 8, "tokens_per_entry": 4, "window": None},
                 {"block_size": 4, "tokens_per_entry": 1, "window": 6},
                 {"block_size": 2, "tokens_per_entry": 1, "window": 4}]
        self.assertEqual(CV.fresh_len(geoms), 6)
        # the shapes of the DSv4 kinds (block 256 / 128-token groups, SWA block 64 window 128, state 4/8)
        self.assertEqual(CV.fresh_len([{"block_size": 256, "tokens_per_entry": 128, "window": None},
                                       {"block_size": 64, "tokens_per_entry": 1, "window": 128},
                                       {"block_size": 8, "tokens_per_entry": 1, "window": 128}]), 130)

    def test_follows_caches_and_run(self):
        recs = [{n: _record(n, L) for n in NAMES} for L in LENS]
        self.assertTrue(all(CV.follows_caches(a, b) for a, b in zip(recs, recs[1:])))
        self.assertFalse(CV.follows_caches(recs[0], recs[2]))
        self.assertFalse(CV.follows_caches(recs[0], {k: v for k, v in recs[1].items() if k != N_T}))
        steps = list(range(len(LENS)))
        run = CV.consecutive_run(steps, steps, None, 5, follow=lambda a, b: CV.follows_caches(recs[a], recs[b]))
        self.assertEqual(run, [0, 1, 2, 3, 4])   # the legacy follows() stops at the first block change

    def test_steps_near_multi_cache(self):
        ref = {"steps": [_step(L) for L in LENS]}
        self.assertEqual(CV.steps_near(ref, 21, slack=2), [0, 1, 2, 3])
        self.assertEqual(CV.steps_near(ref, 21, slack=2, width=2), [])

    def test_refuse_only_unreplayable(self):
        ok = {"steps": [_step(L) for L in LENS[:2]]}
        CV.refuse_multi_cache(ok)          # replayable: no raise
        bad = {"steps": [_step(L) for L in LENS[:2]]}
        bad["steps"][1]["extra"]["kv_caches"][1]["_error"] = "kv_cache not allocated"
        with self.assertRaises(NotImplementedError) as cm:
            CV.refuse_multi_cache(bad)
        self.assertIn(N_S, str(cm.exception))
        self.assertIn("kv_cache not allocated", str(cm.exception))
        nopages = {"steps": [_step(21)]}
        nopages["steps"][0]["extra"]["kv_caches"][2]["kv_window"][0]["pages"] = None
        with self.assertRaises(NotImplementedError):
            CV.steps_near(nopages, 21)

    def test_refusal_reasons(self):
        """Each reason multi_cache_problems refuses for, on its own."""
        def steps(n=2):
            return {"steps": [_step(L) for L in LENS[:n]]}
        units = steps()
        units["steps"][0]["extra"]["kv_caches"][0]["entries_per_block"] = 3     # 3 x 4 != 8 tokens
        changed = steps()
        changed["steps"][1]["extra"]["kv_caches"] = changed["steps"][1]["extra"]["kv_caches"][:2]
        reordered = steps()
        reordered["steps"][1]["extra"]["kv_caches"].reverse()
        block_dim = steps()
        block_dim["steps"][0]["extra"]["kv_caches"][1]["kv_block_dim"] = 1
        for name, ref, want in (("units", units, "entries_per_block"), ("set", changed, "first step"),
                                ("order", reordered, "first step"), ("block_dim", block_dim, "kv_block_dim")):
            with self.assertRaises(NotImplementedError, msg=name) as cm:
                CV.refuse_multi_cache(ref)
            self.assertIn(want, str(cm.exception), name)
        CV.refuse_multi_cache(steps())

    def test_follows_caches_window_never_goes_back(self):
        a, b = _record(N_S, 22), _record(N_S, 23)
        self.assertTrue(CV.follows_caches({N_S: a}, {N_S: b}))
        back = dict(b, kv_window=[dict(b["kv_window"][0], first_block=b["kv_window"][0]["first_block"] - 1)])
        a2 = dict(a, kv_window=[dict(a["kv_window"][0], first_block=a["kv_window"][0]["first_block"] + 1)])
        self.assertFalse(CV.follows_caches({N_S: a2}, {N_S: back}))

    def test_cache_geometry(self):
        g = CV.cache_geometry(_record(N_C, 24), SPEC_C)
        self.assertEqual((g["block_size"], g["tokens_per_entry"], g["window"], g["page_shape"], g["page_dtype"]),
                         (8, 4, None, [2, 6], torch.uint8))
        with self.assertRaises(ValueError):    # the server regrouped the cache with another block size
            CV.cache_geometry(_record(N_S, 24), SPEC_S.copy_with_new_block_size(8))


@unittest.skipUnless(HAVE_VLLM, "needs torch + vllm (CPU)")
class FormatAndAllocTest(unittest.TestCase):
    def test_kv_format_from_spec(self):
        from vllm.v1.kv_cache_interface import get_kv_quant_mode
        fp8 = lambda: "fp8_e4m3fnuz"   # noqa: E731
        ds = MLAAttentionSpec(block_size=256, num_kv_heads=1, max_tp_shards=1, head_size=512, dtype=torch.uint8,
                              tokens_per_state=4, cache_dtype_str="fp8_ds_mla", alignment=576,
                              kv_quant_mode=get_kv_quant_mode("fp8_ds_mla"), state_content_bytes=584)
        idx = MLAAttentionSpec(block_size=256, num_kv_heads=1, head_size=132, dtype=torch.uint8, tokens_per_state=4)
        plain = MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=576, dtype=torch.uint8, cache_dtype_str="fp8",
                                 kv_quant_mode=get_kv_quant_mode("fp8"))
        self.assertEqual(CV.cache_kv_format(ds, torch.uint8, fp8), "bytes:fp8_ds_mla")
        self.assertEqual(CV.cache_kv_format(idx, torch.uint8, fp8), "bytes:uint8")
        self.assertEqual(CV.cache_kv_format(plain, torch.uint8, fp8), "fp8_e4m3fnuz")
        self.assertEqual(CV.cache_kv_format(SPEC_T, torch.float32, fp8), "fp32")
        self.assertEqual(CV.cache_kv_format(SPEC_S, torch.bfloat16, fp8), "bf16")

    def test_kv_values(self):
        t = torch.tensor([[1, 255]], dtype=torch.uint8)
        self.assertEqual(CV.kv_values_of(t, "bytes:fp8_ds_mla", torch).tolist(), [[1.0, 255.0]])
        f = torch.tensor([1.5], dtype=torch.float32)
        self.assertEqual(CV.kv_values_of(f, "fp32", torch).dtype, torch.float32)

    def test_alloc_through_vllm_views_and_bind(self):
        cfg = _cfg()
        m = _Cache("c", SPEC_C, cfg)
        view, bound = CV.alloc_cache(SPEC_C, m, 5, KVCacheLayout.LBNHC, [2, 6], torch.uint8, torch, "cpu", "c")
        self.assertEqual(tuple(view.shape), (5, 1, 2, 6))     # vLLM's [B, H, N, C] view
        self.assertIs(m.kv_cache, bound)                       # bound through the module (squeezed)
        self.assertIs(cfg.compilation_config.static_forward_context["c"].kv_cache, bound)
        self.assertEqual((tuple(bound.shape), bound.dtype), ((5, 2, 6), torch.uint8))
        with self.assertRaises(ValueError):                    # captured pages of another block shape
            CV.alloc_cache(SPEC_C, m, 5, KVCacheLayout.LBNHC, [4, 6], torch.uint8, torch, "cpu", "c")

    def test_alloc_keeps_padded_page_stride(self):
        # fp8_ds_mla: 584 B / token, page padded to a 576 B multiple: the bound view keeps the server's stride
        from vllm.v1.kv_cache_interface import get_kv_quant_mode
        ds = SlidingWindowMLASpec(block_size=64, num_kv_heads=1, max_tp_shards=1, head_size=512, dtype=torch.uint8,
                                  sliding_window=128, cache_dtype_str="fp8_ds_mla", state_content_bytes=584,
                                  alignment=576, kv_quant_mode=get_kv_quant_mode("fp8_ds_mla"))
        m = _Cache("s", ds, _cfg())
        _, bound = CV.alloc_cache(ds, m, 3, KVCacheLayout.LBNHC, [64, 584], torch.uint8, torch, "cpu", "s")
        self.assertEqual(bound.stride(0), ds.page_size_bytes)
        self.assertEqual(ds.page_size_bytes, 37440)

    def test_common_metadata_fields(self):
        kw = dict(query_start_loc=torch.tensor([0, 1]), query_start_loc_cpu=torch.tensor([0, 1]),
                  seq_lens=torch.tensor([3]), seq_lens_cpu_upper_bound=torch.tensor([3]), num_reqs=1,
                  num_actual_tokens=1, max_query_len=1, max_seq_len=3, block_table_tensor=torch.zeros(1, 1),
                  slot_mapping=torch.tensor([2]), causal=True, positions=torch.tensor([2]),
                  is_prefilling=torch.zeros(1, dtype=torch.bool), req_idx=None, _token_to_req_indices_cache=None)
        cm = CV.common_metadata(CommonAttentionMetadata, kw)
        self.assertEqual(int(cm.positions[0]), 2)
        with self.assertRaises(RuntimeError):          # a field vLLM does not have
            CV.common_metadata(CommonAttentionMetadata, dict(kw, not_a_field=1))
        with self.assertRaises(RuntimeError):          # a field the replay does not set nor default on purpose
            CV.common_metadata(CommonAttentionMetadata, {k: v for k, v in kw.items() if k != "positions"})


@unittest.skipUnless(HAVE_VLLM, "needs torch + vllm (CPU)")
class LayerEnvMultiTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.task = self._td.name
        _write_task(self.task)
        _Builder.LOG.clear()
        _FC.seen.clear()
        _Layer.SKIP = ()
        self.env, self.cfg = _env(self.task)
        fc = types.ModuleType("vllm.forward_context")
        fc.set_forward_context = _set_fc
        fc.get_forward_context = lambda: _FC.ctx
        fc.is_forward_context_available = lambda: _FC.ctx is not None
        self._fc = mock.patch.dict(sys.modules, {"vllm.forward_context": fc})
        self._fc.start()
        # no device: LayerEnv.forward asks whether a graph is being captured
        self._cap = mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: False)
        self._cap.start()

    def tearDown(self):
        self._cap.stop()
        self._fc.stop()
        self._td.cleanup()

    def test_build_ctor_and_caches(self):
        env = self.env
        self.assertEqual(tuple(env.layer.topk_buf.shape), (3, 2))     # rebuilt from ctor.json
        self.assertEqual(len(env.layer.streams), 2)
        self.assertIs(env.layer.flag, True)
        self.assertIn("attrs:topk_buf", env.restore.get("ctor_supplied", []))
        self.assertTrue(torch.all(env.layer.w == 1.5))                 # restored strict
        self.assertEqual([c.name for c in env.caches], NAMES)
        self.assertEqual([c.block_size for c in env.caches], [8, 4, 2])
        self.assertEqual([c.fmt for c in env.caches], ["bytes:fp8_ds_mla", "bf16", "fp32"])
        self.assertEqual([type(c.group.metadata_builders[0]) for c in env.caches], [_Builder] * 3)
        self.assertEqual([c.group.layer_names for c in env.caches], [[n] for n in NAMES])
        self.assertIsNone(env.attn)

    def test_eager_case_seeds_slots_and_lazy_metadata(self):
        dc = _cases(self.env)
        cases = dc.eager_cases(None, {})
        self.assertEqual(len(cases), 2)
        kv = cases[0]["args"][2]
        self.assertIsInstance(kv, CV.MultiKV)
        self.assertIsNone(kv.md)                                    # nothing built up front
        st = self.env.cache_records(dc.steps[0]["extra"])
        for c in self.env.caches:
            pages = st[c.name]["kv_window"][0]["pages"]
            self.assertTrue(torch.equal(kv.caches[c.name][:pages.shape[0]], pages), c.name)
        self.assertEqual(int(kv.slots[N_S][0]), (20 // 4 - 3) * 4 + 20 % 4)   # window from block 3
        self.assertEqual(int(kv.slots[N_C][0]), 20 // 8 * 8 + 20 % 8)         # token units
        # case 0, case 1, case 0: each call rebuilds its own metadata (persistent buffers), no stale read
        dc.call(cases[0]["args"])
        dc.call(cases[1]["args"])
        dc.call(cases[0]["args"])
        ctx = _FC.seen[-1]
        self.assertEqual(sorted(ctx.attn_metadata), sorted(NAMES))
        self.assertEqual(sorted(ctx.slot_mapping), sorted(NAMES))
        cm = ctx.attn_metadata[N_T].cm
        self.assertEqual((int(cm.positions[0]), int(cm.seq_lens_cpu_upper_bound[0]), cm.max_seq_len), (20, 21, 21))
        self.assertEqual(cm.seq_lens_cpu_upper_bound.device.type, "cpu")
        self.assertFalse(bool(cm.is_prefilling.any()))

    def test_eager_calls_rebuild_metadata_every_call(self):
        """Persistent builder buffers: case 0, case 1, case 0 again -- the third call's MultiKV already holds
        metadata, which case 1's build has made stale; every eager correctness call rebuilds."""
        dc = _cases(self.env)
        cases = dc.eager_cases(None, {})
        for i in (0, 1, 0, 0):
            n = len(_Builder.LOG)
            dc.call(cases[i]["args"])                    # the fake layer raises on a stale buffer
            self.assertEqual(len(_Builder.LOG) - n, len(NAMES), i)

    def test_eager_timing_builds_metadata_outside_the_samples(self):
        """A timing case builds its metadata at its first eager call and reuses it while the builders hold it;
        after another batch's build (or a graph build) it rebuilds."""
        dc = _cases(self.env)
        tcs = dc.timing_cases(None, {})
        eager = dc.eager_cases(None, {})
        a = tcs[0]["args"]
        n = len(_Builder.LOG)
        dc.call(a)                                       # after the graph builds: rebuilt once
        self.assertEqual(len(_Builder.LOG) - n, len(NAMES))
        n = len(_Builder.LOG)
        for _ in range(3):
            dc.call(a)                                   # the timed samples: no builder work
        self.assertEqual(len(_Builder.LOG), n)
        dc.call(eager[1]["args"])                        # another batch rewrites the persistent buffers
        n = len(_Builder.LOG)
        dc.call(a)                                       # stale -> rebuilt (the fake layer would raise)
        self.assertEqual(len(_Builder.LOG) - n, len(NAMES))
        self.env.prepare_graph(a[2])
        n = len(_Builder.LOG)
        dc.call(a)                                       # a graph build in between -> rebuilt
        self.assertEqual(len(_Builder.LOG) - n, len(NAMES))

    def test_sequence_shares_caches_across_block_changes(self):
        dc = _cases(self.env, seq_steps=5, min_seq_steps=4, fresh_steps=0)
        seq = dc.sequence_cases(None, {})
        self.assertEqual(len(seq), 5)
        kvs = [c["args"][2] for c in seq]
        self.assertTrue(all(k.bufs is kvs[0].bufs for k in kvs))     # one cache set, seeded once
        for c in seq:
            dc.call(c["args"])
        # the state cache (block 2) crossed blocks: the token of every step is in the shared cache
        t = kvs[0].caches[N_T]
        for c, L in zip(seq, LENS):
            x, pos = c["args"][0][0], L - 1
            slot = int(c["args"][2].slots[N_T][0])
            self.assertTrue(torch.allclose(t[slot // 2, slot % 2], x[0, :3].float() + pos))
        # the compressed cache got its group-end entry (position 23)
        s = int(seq[3]["args"][2].slots[N_C][0])
        self.assertNotEqual(int(kvs[0].caches[N_C][s // 8, (s % 8) // 4].sum()), 0)

    def test_fresh_sequence_per_cache(self):
        dc = _cases(self.env)
        fresh = dc.fresh_sequence()
        self.assertEqual(len(fresh), 6)                               # fresh_len of the three caches
        kv = fresh[-1]["args"][2]
        self.assertEqual({n: tuple(v.shape) for n, v in kv.caches.items()},
                         {N_C: (2, 2, 6), N_S: (3, 4, 2), N_T: (4, 2, 3)})   # bps blocks + scratch each
        self.assertEqual([int(kv.slots[n][0]) for n in NAMES], [5, 5, 5])
        for c in fresh:
            dc.call(c["args"])

    def test_kv_write_api_per_cache(self):
        dc = _cases(self.env)
        cases = dc.kv_write_cases(None, {})
        self.assertEqual(sorted(cases[0]["seed"]), sorted(NAMES))
        self.assertEqual(dc.kv_format(), {N_C: "bytes:fp8_ds_mla", N_S: "bf16", N_T: "fp32"})
        self.assertEqual(dc.kv_caches(), NAMES)
        dc.call(cases[0]["args"])
        after = dc.kv_written(cases[0]["args"])
        self.assertFalse(torch.equal(after[N_T], cases[0]["seed"][N_T]))
        self.assertTrue(torch.equal(dc.kv_written(cases[0]["args"], cache=N_T), after[N_T]))

    def test_replay_builds_graph_metadata_once_before_capture(self):
        dc = _cases(self.env)
        bundle = dc.replay(None, {})
        built = [x for x in _Builder.LOG if x[1] == "graph"]
        self.assertEqual(sorted(b[0] for b in built), sorted(NAMES))
        bundle["fill"](bundle["cases"][0])
        bundle["run"]()                                               # eager warm-up: per-call build
        n = len(_Builder.LOG)
        with mock.patch.object(torch.cuda, "is_available", lambda: True), \
                mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: True):
            bundle["run"]()                                           # "capturing": no build inside
        self.assertEqual(len(_Builder.LOG), n)
        self.assertTrue(all(md.graph for md in _FC.seen[-1].attn_metadata.values()))

    def test_capture_without_prebuilt_metadata_refused(self):
        dc = _cases(self.env)
        a = dc.args(dc.steps[0])
        with mock.patch.object(torch.cuda, "is_available", lambda: True), \
                mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: True):
            with self.assertRaises(RuntimeError):
                dc.call(a)

    def test_kv_write_check_per_cache(self):
        mp = _load_mp("_t6b_mp")
        h = _harness_lib()
        dc = _cases(self.env)
        book = mp.RefBook(h)
        ok, rep = mp.check_kv_write_caches_book(h, book, dc.call, dc.kv_write_cases(h, {}), dc.kv_written,
                                                dc.kv_format())
        self.assertTrue(ok)
        names = sorted({r["case"].split("[")[0] for r in rep})
        self.assertEqual(names, sorted(f"kv_write:{n}" for n in NAMES))
        # candidate leg: the state cache's write skipped -> only kv_write:<state> fails
        _Layer.SKIP = (N_T,)
        cand = mp.RefBook(h, book.dump())
        ok2, rep2 = mp.check_kv_write_caches_book(h, cand, dc.call, dc.kv_write_cases(h, {}), dc.kv_written,
                                                  dc.kv_format())
        self.assertFalse(ok2)
        bad = {r["case"].split("[")[0] for r in rep2 if not r["correct"]}
        self.assertEqual(bad, {f"kv_write:{N_T}"})
        self.assertEqual(cand.mismatches(), [])
        # the packed (bytes) cache skipped -> kv_write:<compressed> fails
        _Layer.SKIP = (N_C,)
        cand = mp.RefBook(h, book.dump())
        _, rep3 = mp.check_kv_write_caches_book(h, cand, dc.call, dc.kv_write_cases(h, {}), dc.kv_written,
                                                dc.kv_format())
        self.assertEqual({r["case"].split("[")[0] for r in rep3 if not r["correct"]}, {f"kv_write:{N_C}"})

    def test_skip_kv_write_control_restores_every_cache(self):
        vf = _load("_t6b_vf", os.path.join(_SCRIPTS, "verify_freeze.py"))
        dc = _cases(self.env)
        orig = os.path.join(self.task, "orig_impl.py")
        with open(orig, "w") as fh:
            fh.write("import torch\nclass Impl(torch.nn.Module):\n"
                     "    def forward(self, *a, **k):\n        return self.inner(*a, **k)\n")
        for name, only in (("skip_kv_write", None), (f"skip_kv_write@{N_S}", N_S)):
            src = vf.render_control(name, orig, "Impl", 0.01, os.path.join(_SCRIPTS, "layer_capture.py"),
                                    multi_cache=True)
            mod = types.ModuleType("_ctl")   # vllm.forward_context is the fake (setUp)
            exec(compile(src, "<ctl>", "exec"), mod.__dict__)
            wrapper = mod.Impl()
            wrapper.inner = self.env.layer
            case = dc.kv_write_cases(None, {})[3]
            kv = case["args"][2]
            before = {n: t.clone() for n, t in kv.caches.items()}
            self.env.bind(kv)
            with self.env.forward_context(kv):
                wrapper(*case["args"][0])
            for n in NAMES:
                same = torch.equal(kv.caches[n], before[n])
                self.assertEqual(same, only is None or n == only, (name, n))

    def test_skip_kv_write_control_survives_the_profile_run(self):
        """The profile run (no attention metadata, no cache bound: LayerEnv.profile_run on a candidate leg) goes
        through the control's forward too: skip_kv_write has nothing to undo there and must not fail (bring-up:
        every DSv4 kind's skip_kv_write pool died in setup with 'layer has no KV cache' / find_kv_cache)."""
        vf = _load("_t6b_vf", os.path.join(_SCRIPTS, "verify_freeze.py"))
        orig = os.path.join(self.task, "orig_impl.py")
        with open(orig, "w") as fh:
            fh.write("import torch\nclass Impl(torch.nn.Module):\n"
                     "    def forward(self, *a, **k):\n        return self.inner(*a, **k)\n")
        for c in self.env.caches:       # as before the worker binds any cache
            CV.bind_cache(c.module, torch.zeros(0, 1, 1, 1))
        step = self.env.ref["steps"][0]
        for name in ("skip_kv_write", f"skip_kv_write@{N_S}"):
            src = vf.render_control(name, orig, "Impl", 0.01, os.path.join(_SCRIPTS, "layer_capture.py"),
                                    multi_cache=True)
            mod = types.ModuleType("_ctl")
            exec(compile(src, "<ctl>", "exec"), mod.__dict__)
            wrapper = mod.Impl()
            wrapper.inner = self.env.layer
            before = getattr(self.env.layer, "profiled", 0)
            self.env.layer, inner = wrapper, self.env.layer
            try:
                self.env.profile_run(step)
            finally:
                self.env.layer = inner
            self.assertEqual(inner.profiled, before + 1, name)

    def test_run_seeds_every_cache_from_the_first_step(self):
        """Before any call, a run's compact caches hold the FIRST step's window pages (later steps read what
        the layer wrote), not a later step's."""
        dc = _cases(self.env, seq_steps=5, min_seq_steps=4, fresh_steps=0)
        seq = dc.sequence_cases(None, {})
        st = self.env.cache_records(dc.steps[0]["extra"])
        for c in self.env.caches:
            pages = st[c.name]["kv_window"][0]["pages"]
            got = seq[0]["args"][2].caches[c.name][:pages.shape[0]]
            self.assertTrue(torch.equal(got, pages.to(got.dtype)), c.name)

    def test_run_refuses_caches_disagreeing_on_seq_lens(self):
        dc = _cases(self.env)
        ex = dc.steps[0]["extra"]
        bad = dict(ex, kv_caches=[dict(e) for e in ex["kv_caches"]])
        w = bad["kv_caches"][1]["kv_window"][0]
        bad["kv_caches"][1]["kv_window"] = [dict(w, seq_len=int(w["seq_len"]) + 1)]
        with self.assertRaises(ValueError) as cm:
            self.env.run_kv([bad])
        self.assertIn("disagree", str(cm.exception))

    def test_fresh_caches_seeded_with_the_window_pages_cycled(self):
        dc = _cases(self.env)
        fresh = dc.fresh_sequence()
        kv = fresh[0]["args"][2]
        st = self.env.cache_records(dc.steps[dc.sigs()[0][3][0]]["extra"])
        for c in self.env.caches:
            p = st[c.name]["kv_window"][0]["pages"]
            bps = (len(fresh) - 1) // c.block_size + 1
            want = p[torch.arange(bps) % p.shape[0]].to(kv.caches[c.name].dtype)
            self.assertTrue(torch.equal(kv.caches[c.name][:bps], want), c.name)

    def test_backend_kernel_block_split_refused(self):
        with mock.patch.object(_Backend, "get_supported_kernel_block_sizes", staticmethod(lambda spec=None: [4])):
            with self.assertRaises(NotImplementedError) as cm:
                _env(self.task)
        self.assertIn("kernel blocks", str(cm.exception))

    def test_layer_cache_mismatch_refused(self):
        steps = torch.load(os.path.join(self.task, "reference_io", "rank0.pt"), weights_only=False)
        for s in steps["steps"]:
            s["extra"]["kv_caches"] = s["extra"]["kv_caches"][:2]
        torch.save(steps, os.path.join(self.task, "reference_io", "rank0.pt"))
        with self.assertRaises(RuntimeError) as cm:
            _env(self.task)
        self.assertIn(N_T, str(cm.exception))


@unittest.skipUnless(HAVE_VLLM, "needs torch + vllm (CPU)")
class HarnessFormatsTest(unittest.TestCase):
    def setUp(self):
        self.mp = _load_mp("_t6b_mp2")
        self.h = _harness_lib()

    def test_bytes_compare(self):
        s = torch.zeros(10)
        a = s.clone()
        a[:4] = torch.tensor([10., 20., 30., 40.])
        ok, frac, _ = self.mp.correct_kv_bytes((a, s), (a.clone(), s), "bytes:x")
        self.assertTrue(ok)
        self.assertEqual(frac, 0.0)
        self.assertFalse(self.mp.correct_kv_bytes((s.clone(), s), (a, s), "bytes:x")[0])   # skipped write
        c = a.clone()
        c[:4] += 7                                      # a wrong value
        self.assertFalse(self.mp.correct_kv_bytes((a, s), (c, s), "bytes:x")[0])
        self.assertTrue(self.mp.correct_kv_bytes((s.clone(), s), (s.clone(), s), "bytes:x")[0])  # nothing written
        self.assertFalse(self.mp.correct_kv_bytes((a[:9], s[:9]), (a, s), "bytes:x")[0])        # another shape

    @staticmethod
    def _ds_mla_block_page(bs, g):
        """One vLLM block page [bs, 584] in **block** layout: all data then all UE8M0 scales."""
        data = torch.randint(1, 200, (bs, 576), generator=g).float()
        # scales after data; keep exponents in a sane UE8M0 band
        scale = torch.zeros(bs, 8)
        scale[:, :7] = torch.randint(118, 122, (bs, 7), generator=g).float()
        flat = torch.cat([data.reshape(-1), scale.reshape(-1)], 0)
        return flat.reshape(bs, 584)

    def test_bytes_compare_field_aware_ds_mla(self):
        """``bytes:fp8_ds_mla`` uses vLLM block layout: decoded fp8×UE8M0 one-code, bf16 one-code.
        A bare scale+1 with stale codes fails; a one-code fp8 flip passes. Unknown shapes stay exact."""
        g = torch.Generator().manual_seed(0)
        # seed == native so only cand edits count as written (matches real kv_write cases)
        rec = self._ds_mla_block_page(64, g)
        s = rec.clone()
        # one fp8 code apart on token 0's first code byte (still within decoded one-code)
        x = rec.clone()
        x.reshape(-1)[0] = (x.reshape(-1)[0] + 1).clamp(max=255)
        ok, frac, note = self.mp.correct_kv_bytes((x, s), (rec, s), "bytes:fp8_ds_mla")
        self.assertTrue(ok, (frac, note))
        self.assertIn("field-aware ds_mla block", note)
        # bare scale+1 on token 0 with known-finite fp8 codes → ~2x → fail
        x = rec.clone()
        xf = x.reshape(-1)
        xf[:448] = 0x38
        ref1 = x.clone()
        s1 = ref1.clone()
        xf[64 * 576] = (xf[64 * 576] + 1).clamp(max=255)
        ok, frac, note = self.mp.correct_kv_bytes((x, s1), (ref1, s1), "bytes:fp8_ds_mla")
        self.assertFalse(ok, (frac, note))
        # bf16 high-byte +1 on every rope element → far → fail
        x = rec.clone()
        xf = x.reshape(-1)
        for t in range(64):
            base = t * 576 + 448
            xf[base:base + 128:2] = (xf[base:base + 128:2] + 1).clamp(max=255)
        ok, frac, note = self.mp.correct_kv_bytes((x, s), (rec, s), "bytes:fp8_ds_mla")
        self.assertFalse(ok, (frac, note))
        # many far code bytes on token 0 → fail
        x = rec.clone()
        xf = x.reshape(-1)
        far = torch.rand(448, generator=g) < 0.5
        xf[:448][far] = (xf[:448][far] + 40) % 255 + 1
        ok, frac, note = self.mp.correct_kv_bytes((x, s), (rec, s), "bytes:fp8_ds_mla")
        self.assertFalse(ok, (frac, note))
        # unknown packed shape: still exact
        z = torch.zeros(8)
        n = z.clone(); n[:4] = 5.0
        cand = n.clone(); cand[1] = 6.0
        self.assertFalse(self.mp.correct_kv_bytes((cand, z), (n, z), "bytes:x")[0])
        n = z.clone(); n[0] = 5.0
        cand = n.clone(); cand[1] = 5.0
        self.assertFalse(self.mp.correct_kv_bytes((cand, z), (n, z), "bytes:x")[0])

    def test_bytes_compare_through_kv_compare(self):
        cmp = self.mp.kv_compare(self.mp.correct_kv_cache, self.h)   # correct_kv_cache: mp_harness's (design §5.4)
        # unknown short shape: exact path
        s = torch.zeros(8)
        a = s.clone()
        a[:4] = 100.0
        b = a.clone()
        b[0] = 101.0
        self.assertTrue(cmp((a, s), (a.clone(), s), "bytes:other")[0])
        self.assertFalse(cmp((b, s), (a, s), "bytes:other")[0])
        # known ds_mla block page: ±1 code on first fp8 byte passes
        g = torch.Generator().manual_seed(1)
        s = torch.zeros(2, 584)
        a = self._ds_mla_block_page(2, g)
        b = a.clone(); b.reshape(-1)[0] = (b.reshape(-1)[0] + 1).clamp(max=255)
        self.assertTrue(cmp((b, s), (a, s), "bytes:fp8_ds_mla")[0])

    def test_fp32_compare_in_bf16_codes(self):
        cmp = self.mp.kv_compare(self.mp.correct_kv_cache, self.h)   # correct_kv_cache: mp_harness's (design §5.4)
        s = torch.zeros(64)
        a = s.clone()
        a[:32] = torch.linspace(1, 2, 32)
        self.assertTrue(cmp((a * (1 + 1e-6), s), (a, s), "fp32")[0])     # fp32 rounding noise
        self.assertFalse(cmp((a * 1.1, s), (a, s), "fp32")[0])
        self.assertTrue(cmp((a, s), (a, s), "bf16")[0])                  # value formats unchanged

    def test_single_cache_path_unchanged(self):
        """Identity guard: a str kv_format goes through mp.check_kv_write (the path _correct_body takes), its
        comparison swapped through book.wrap(..., owner=mp.KV_CHECK): native records, candidate replays."""
        mp, seen, calls = self.mp, [], []

        class Cases:
            def kv_write_cases(self, h, meta):
                return [{"sig": "c", "args": "a", "seed": torch.zeros(4)}]

            def kv_written(self, args):
                return torch.ones(4)

            def kv_format(self):
                return "bf16"

            def call(self, args):
                calls.append(args)

        def cmp(out, ref, fmt):
            seen.append((fmt, ref is None))
            return True, 0.0

        cs = Cases()
        with mock.patch.object(mp.KV_CHECK, "correct_kv_cache", cmp):
            book = mp.RefBook(self.h)
            check = book.wrap("kv_write", mp.check_kv_write, attr="correct_kv_cache", owner=mp.KV_CHECK)
            ok, rep = check(cs.call, cs.kv_write_cases(self.h, {}), cs.kv_written, cs.kv_format())
            self.assertEqual((ok, [r["case"] for r in rep], calls, seen), (True, ["kv_write[0]:c"], ["a"], []))
            cand = mp.RefBook(self.h, book.dump())
            check = cand.wrap("kv_write", mp.check_kv_write, attr="correct_kv_cache", owner=mp.KV_CHECK)
            ok, rep = check(cs.call, cs.kv_write_cases(self.h, {}), cs.kv_written, cs.kv_format())
            self.assertEqual((ok, seen, cand.mismatches()), (True, [("bf16", False)], []))
            self.assertIs(mp.KV_CHECK.correct_kv_cache, cmp)      # restored after each call


@unittest.skipUnless(HAVE_VLLM, "needs torch + vllm (CPU)")
class VerifyFreezeMultiTest(unittest.TestCase):
    def setUp(self):
        self.vf = _load("_t6b_vf2", os.path.join(_SCRIPTS, "verify_freeze.py"))

    def test_single_cache_control_text_unchanged(self):
        """Identity guard: the single-cache control source is the pre-T6b one, byte for byte (checked-in golden
        render of the pre-T6b verify_freeze)."""
        with open(_GOLDEN_CONTROLS) as fh:
            golden = json.load(fh)["controls"]
        self.assertEqual(len(golden), 12)
        for n in ("noop", "within_tol", "scale_out", "rank_skew", "stale_output", "skip_kv_write"):
            for dec in (False, True):
                self.assertEqual(self.vf.render_control(n, "/t/a.py", "Impl", 0.02, "/t/lc.py", decoder=dec),
                                 golden[f"{n}|decoder={dec}"], (n, dec))

    def test_per_cache_control_rule(self):
        rep = {"rank0": {"sequence": [{"case": f"kv_write:{N_S}[0]:fresh1", "correct": False, "max_rel_err": None}]}}
        good, _ = self.vf.eval_control(f"skip_kv_write@{N_S}", False, None, rep, 1, False)
        self.assertTrue(good)
        good, summary = self.vf.eval_control(f"skip_kv_write@{N_S}", True, None, {"rank0": {}}, 1, False)
        self.assertFalse(good)

    def test_control_names_accepted(self):
        with tempfile.TemporaryDirectory() as task:
            with self.assertRaises(FileNotFoundError):      # parsed fine, then meta.json is missing
                self.vf.main(["--task", task, "--controls", f"skip_kv_write@{N_S},noop"])
            with self.assertRaises(SystemExit):
                self.vf.main(["--task", task, "--controls", "skip_kv_write@"])

    def test_multi_cache_task_detection(self):
        with tempfile.TemporaryDirectory() as task:
            os.makedirs(os.path.join(task, "facts"))
            j = os.path.join(task, "facts", "kv.json")
            with open(j, "w") as fh:
                json.dump({"caches": [{"key": "a"}, {"key": "b"}]}, fh)
            self.assertTrue(self.vf.multi_cache_task(task))
            with open(j, "w") as fh:
                json.dump({"caches": [{"key": "a"}, {"key": "b", "status": "no_cache"}]}, fh)
            self.assertFalse(self.vf.multi_cache_task(task))
            os.remove(j)
            self.assertFalse(self.vf.multi_cache_task(task))

    def test_one_prefix_registered_cache_is_per_cache(self):
        """A legacy (one-cache) record of a cache module registered by its prefix is replayed per cache, so its
        controls take the per-cache skip_kv_write (bring-up: swa_hash got the single-cache control); an
        Attention named by its layer_name keeps the single-cache control."""
        with tempfile.TemporaryDirectory() as task:
            os.makedirs(os.path.join(task, "facts"))
            leg = {"key": "m.l.attn", "layer_name": "m.l.attn", "attn_module": "attn", "block_size": 4}
            p = os.path.join(task, "facts", "kv.json")
            with open(p, "w") as fh:
                json.dump({"multi_cache": False, "caches": [leg]}, fh)
            self.assertFalse(self.vf.multi_cache_task(task))
            with open(p, "w") as fh:
                json.dump({"multi_cache": False, "caches": [dict(leg, registered_by_prefix=True)]}, fh)
            self.assertTrue(self.vf.multi_cache_task(task))


@unittest.skipUnless(HAVE_VLLM, "needs torch + vllm (CPU)")
class ProfileRunTest(unittest.TestCase):
    """A layer whose parent model supplies side streams gets one eager call without attention metadata at
    build (the worker's profile run), so its first side-stream use is not inside a graph capture (bring-up:
    csa_hash hung in the harness's graph-replay capture, hipBLASLt's first GEMM on an aux stream)."""

    def test_ctor_streams(self):
        self.assertEqual(CV.ctor_streams({"extras": {"aux": {"streams": 3}, "flag": True,
                                                     "buf": {"shape": [1], "dtype": "int32", "share_id": 0}}}), 3)
        self.assertEqual(CV.ctor_streams({"extras": {"flag": True}}), 0)
        self.assertEqual(CV.ctor_streams(None), 0)

    def test_step_num_tokens(self):
        self.assertEqual(CV.step_num_tokens({"extra": {"seq_lens": torch.tensor([5, 6, 7])}}, torch), 3)
        self.assertEqual(CV.step_num_tokens({"args": [None, torch.zeros(4, 2)]}, torch), 4)
        self.assertEqual(CV.step_num_tokens({"args": [], "kwargs": {}}, torch), 1)

    def test_build_with_streams_profiles_once(self):
        with tempfile.TemporaryDirectory() as task:
            _write_task(task)
            _FC.seen.clear()
            env, cfg = _env(task)
            self.assertEqual(getattr(env.layer, "profiled", 0), 1)
            prof = [c for c in _FC.seen if c.attn_metadata is None]
            self.assertEqual(len(prof), 1)
            self.assertEqual(prof[0].num_tokens, 1)     # one token per captured sequence
            # nothing the profile run did touched a cache: the replay starts from the captured pages
            with _fake_vllm(cfg), mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: False):
                dc = _cases(env)
                out = dc.call(dc.args(dc.steps[0]))
            self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(env.layer.profiled, 1)

    def test_build_without_streams_no_profile(self):
        with tempfile.TemporaryDirectory() as task:
            _write_task(task)
            path = os.path.join(task, "layer_weights", "ctor.json")
            with open(path) as fh:
                ctor = json.load(fh)
            ctor["extras"] = {k: v for k, v in ctor["extras"].items() if not (isinstance(v, dict) and "streams" in v)}
            with open(path, "w") as fh:
                json.dump(ctor, fh)
            with mock.patch.object(_Layer, "__init__", _no_streams_init(_Layer.__init__)):
                _FC.seen.clear()
                env, _ = _env(task)
            self.assertEqual(getattr(env.layer, "profiled", 0), 0)
            self.assertFalse([c for c in _FC.seen if c.attn_metadata is None])


def _no_streams_init(orig):
    def init(self, vllm_config, prefix, topk_buf=None, streams=None, flag=False):
        orig(self, vllm_config, prefix, topk_buf=topk_buf, streams=None, flag=flag)
    return init


@unittest.skipUnless(HAVE_VLLM, "needs torch + vllm (CPU)")
class SingleCacheBuildTest(unittest.TestCase):
    """An ``Attention`` named by its ``layer_name`` (MiMo / Qwen) keeps the single-cache LayerEnv: one builder,
    ``env.attn`` / ``env.layer_name``, no per-cache state, restore without ctor extras."""

    def test_legacy_build(self):
        class Std(nn.Module):
            def __init__(self, name, cfg):
                super().__init__()
                self.layer_name, self.kv_cache = name, torch.tensor([])
                cfg.compilation_config.static_forward_context[name] = self

            def get_kv_cache_spec(self, c):
                return SPEC_S

            def get_attn_backend(self):
                return _Backend

        class StdLayer(nn.Module):
            def __init__(self, vllm_config, prefix):
                super().__init__()
                self.w = nn.Parameter(torch.ones(2))
                self.self_attn = nn.Module()
                self.self_attn.attn = Std(prefix + ".self_attn.attn", vllm_config)

        with tempfile.TemporaryDirectory() as task:
            _write_task(task)
            os.remove(os.path.join(task, "layer_weights", "ctor.json"))
            LC.dump_layer_weights(StdLayer(_cfg(), P), task, rank=0)
            leg = {"kv_window": [], "block_size": 4, "layer_name": P + ".self_attn.attn"}
            torch.save({"steps": [{"args": [], "extra": leg}]}, os.path.join(task, "reference_io", "rank0.pt"))
            with _fake_vllm(_cfg()):
                env = CV.LayerEnv.build(task, {"model_path": "m"}, 0, 1, StdLayer, prefix=P, engine={},
                                        default_dtype=None, device="cpu")
        self.assertIsNone(env.caches)
        self.assertEqual(env.layer_name, P + ".self_attn.attn")
        self.assertIs(env.attn, env.layer.self_attn.attn)
        self.assertEqual(env.builder.names, [P + ".self_attn.attn"])
        self.assertNotIn("ctor_supplied", env.restore)


@unittest.skipUnless(HAVE_VLLM, "needs torch + vllm (CPU)")
class SingleCacheIdentityTest(unittest.TestCase):
    """Identity guards: the single-cache replay helpers behave as before T6b."""

    def test_per_cache_mode_single_attention(self):
        att = types.SimpleNamespace(layer_name="m.l.attn")
        self.assertFalse(CV.per_cache_mode([("m.l.attn", "attn", att)]))
        self.assertTrue(CV.per_cache_mode([("m.l.swa", "swa", types.SimpleNamespace())]))
        self.assertTrue(CV.per_cache_mode([("a", "a", att), ("b", "b", att)]))
        self.assertFalse(CV.per_cache_mode([]))

    def test_legacy_steps_near_and_runs(self):
        kws = lambda L, fb=0: {"kv_window": [{"seq_len": L, "first_block": fb}], "block_size": 4}  # noqa: E731
        steps = [{"extra": kws(L)} for L in (10, 11, 12, 13)]
        self.assertEqual(CV.steps_near({"steps": steps}, 10, slack=1), [0, 1, 2])
        self.assertEqual(CV.consecutive_run(steps, [0, 1, 2, 3], 4, 5), [0, 1, 2])   # block change at 13


if __name__ == "__main__":
    unittest.main()
