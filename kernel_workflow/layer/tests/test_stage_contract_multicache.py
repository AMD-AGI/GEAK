"""CPU tests (T6c c4.1 / c4.2): the Contract's stage harness and LAYER judgement for a multi-cache,
multi-stream layer (DeepSeek-V4-shaped, generic).

B1 (stage_cases.StageCases on a layer replayed per KV cache, the fake vLLM of test_multicache_replay):
a ``kv: True`` stage gets the step's ``MultiKV`` and the forward context of ``LayerEnv.forward_context``
(every cache bound, per-cache metadata built for the call -- the fake layer raises on a stale persistent
builder buffer), a stage without kv gets the no-metadata context; the replay builds the graph metadata
once before its capture; timing cases are prepared like DecoderCases'; a ``kv_write`` declaration on such
a layer is refused at setup; the index-set writer hooks use the stage call's token count.

B2 (contract_stage under ``meta.compare`` form ``carried``): LAYER is judged by layer_compare.carried_err
with the native side's aux from the capture (boundary base, router gap, no alternative), as the unittest
judges a candidate; calibrate's offline margin reads the carried control records (a carried case's error
is independent of the tol); a kv_write on a per-cache layer fails check-refs' STAGE_IO check.
"""

import contextlib
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, _HERE)

try:
    import torch
    from torch import nn
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
    nn = types.SimpleNamespace(Module=object)   # torch-free CI: the class bodies below still evaluate; they skip

import contract_stage as CS  # noqa: E402

if HAVE_TORCH:
    import test_multicache_replay as TM  # noqa: E402
    import stage_cases as SC  # noqa: E402
    import layer_compare as LCMP  # noqa: E402
    HAVE_VLLM = TM.HAVE_VLLM
else:
    HAVE_VLLM = False


# ---------------------------------------------------------------------------------------------------------
# B1: StageCases on a per-cache layer
# ---------------------------------------------------------------------------------------------------------

def _stage(env, task, io, fn, **kw):
    c = SC.StageCases(task, layer_task=task, native_dir=task, stage="s", target="x:y", prefix=TM.P,
                      contexts=[21], widths=[1], **kw)
    c.env, c.io, c.fn = env, io, fn
    c.kv_write, c.candidate, c.rank, c.S = None, False, 0, None
    c.spec = {"id": "s", "inputs": [{"name": "positions", "draw": "keep"}], "outputs": [{"name": "y"}]}
    return c


def _step_inputs(env):
    def inputs(_S, i, _r):
        st = env.ref["steps"][i]
        return {"x": st["args"][0], "positions": st["args"][1]}
    return inputs


@unittest.skipUnless(HAVE_VLLM, "needs torch + vllm (CPU)")
class StageCasesPerCacheTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.task = self._td.name
        TM._write_task(self.task)
        TM._Builder.LOG.clear()
        TM._FC.seen.clear()
        TM._Layer.SKIP = ()
        self.env, self.cfg = TM._env(self.task)
        fc = types.ModuleType("vllm.forward_context")
        fc.set_forward_context = TM._set_fc
        fc.get_forward_context = lambda: TM._FC.ctx
        fc.is_forward_context_available = lambda: TM._FC.ctx is not None
        self._fc = mock.patch.dict(sys.modules, {"vllm.forward_context": fc})
        self._fc.start()
        self._cap = mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: False)
        self._cap.start()
        self.kv_io = {"kv": True, "inputs": _step_inputs(self.env),
                      "ref": lambda S, i, X, r: (torch.zeros(1, dtype=torch.float64),)}
        # the "stage" here is the whole fake layer: it reads every cache's metadata of the forward context
        self.kv_fn = lambda layer, x, positions, kv: layer(x, positions)

    def tearDown(self):
        self._cap.stop()
        self._fc.stop()
        self._td.cleanup()

    def test_kv_stage_calls_get_the_layers_per_cache_context(self):
        c = _stage(self.env, self.task, self.kv_io, self.kv_fn)
        a0, a1 = c.stage_args(0), c.stage_args(1)
        self.assertEqual(sorted(a0[1].bufs), sorted(TM.NAMES))          # one compact cache per registry name
        outs = []
        for a in (a0, a1, a0):                                           # persistent builder buffers: rebuilt per call
            n = len(TM._Builder.LOG)
            outs.append(c.call(a)[0])
            self.assertEqual(len(TM._Builder.LOG) - n, len(TM.NAMES))
        ctx = TM._FC.seen[-1]
        self.assertEqual(sorted(ctx.attn_metadata), sorted(TM.NAMES))
        self.assertEqual(sorted(ctx.slot_mapping), sorted(TM.NAMES))
        self.assertEqual(ctx.num_tokens, 1)
        # the same numbers as the layer task's own call of that step (DecoderCases / LayerEnv.forward)
        dc = TM._cases(self.env)
        ref = dc.call(dc.args(dc.steps[0]))
        self.assertTrue(torch.equal(outs[0], ref))

    def test_stage_without_kv_gets_the_no_metadata_context(self):
        io = {"kv": False, "inputs": _step_inputs(self.env), "ref": self.kv_io["ref"]}
        c = _stage(self.env, self.task, io, lambda layer, x, positions: x * 2)
        a = c.stage_args(0)
        self.assertIsNone(a[1])
        c.call(a)
        ctx = TM._FC.seen[-1]
        self.assertIsNone(ctx.attn_metadata)
        self.assertEqual(ctx.num_tokens, 1)

    def test_replay_builds_graph_metadata_once_before_capture(self):
        c = _stage(self.env, self.task, self.kv_io, self.kv_fn)
        bundle = c.replay(None, {})
        built = [x for x in TM._Builder.LOG if x[1] == "graph"]
        self.assertEqual(sorted(b[0] for b in built), sorted(TM.NAMES))
        bundle["fill"](bundle["cases"][0])
        bundle["run"]()                                                  # eager warm-up
        n = len(TM._Builder.LOG)
        with mock.patch.object(torch.cuda, "is_available", lambda: True), \
                mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: True):
            bundle["run"]()                                              # "capturing": nothing built inside
        self.assertEqual(len(TM._Builder.LOG), n)
        self.assertTrue(all(md.graph for md in TM._FC.seen[-1].attn_metadata.values()))

    def test_timing_cases_build_metadata_outside_the_samples(self):
        c = _stage(self.env, self.task, self.kv_io, self.kv_fn)
        tcs = c.timing_cases(None, {})
        kv = tcs[0]["args"][1]
        self.assertTrue(kv.reuse_md)
        self.assertIsNotNone(kv.md_graph)
        c.call(tcs[0]["args"])
        n = len(TM._Builder.LOG)
        for _ in range(3):
            c.call(tcs[0]["args"])                                       # timed samples: no builder work
        self.assertEqual(len(TM._Builder.LOG), n)

    def _setup(self, spec, io):
        """StageCases.setup with the layer env stood in (DecoderCases.setup builds it; tested elsewhere)."""
        ref = types.SimpleNamespace(STAGE_IO={"s": io})
        c = SC.StageCases(self.task, layer_task=self.task, native_dir=self.task, stage="s", target="x:y",
                          prefix=TM.P, contexts=[21], widths=[1])

        def base_setup(this, h, meta, rank, world):
            this.env = self.env
        with mock.patch.object(SC.cv.DecoderCases, "setup", base_setup), \
                mock.patch.object(CS, "load_contract", return_value=({"stages": [spec]}, ref)):
            c.setup(types.SimpleNamespace(), {"target_callable": "os.path:join"}, 0, 1)
        return c

    def test_kv_write_on_a_per_cache_layer_is_refused_at_setup(self):
        lay = {"kv_strides": {"page": 8, "head": 8, "pos": 2, "v_offset": 0}, "kv_fmt": "bf16", "kv_heads": 1,
               "qk": 2, "v": 0, "block_size": 4}
        spec = {"id": "s", "kv": True, "outputs": [{"name": "y"}], "numerics": {"tol": 0.1},
                "kv_write": {"layout": lay, "numerics": {"tol": 0.1}}}
        with self.assertRaises(NotImplementedError) as cm:
            self._setup(spec, dict(self.kv_io, native=self.kv_fn))
        self.assertIn("kv_write_skip", str(cm.exception))
        ok = self._setup(dict(spec, kv_write=None, kv_write_skip="every call writes its own slots"),
                         dict(self.kv_io, native=self.kv_fn))
        self.assertIsNone(ok.kv_write)


@unittest.skipUnless(HAVE_VLLM, "needs torch + vllm (CPU)")
class IndexSetStageCallTest(unittest.TestCase):
    """A stage runs the index-set writer without the layer's forward (whose pre-hook sets the call's token
    count): the forward context of the stage call sets it, so rows [:n] of THIS call are canonicalised."""

    class _Writer(nn.Module):
        def __init__(self, buf):
            super().__init__()
            self.buf = buf

        def forward(self, x):
            n = x.shape[0]
            k = self.buf.shape[1]
            self.buf[:n].copy_(torch.arange(k, 0, -1, dtype=self.buf.dtype).expand(n, k) - 1)  # descending set
            return x

    class _L(nn.Module):
        def __init__(self, buf):
            super().__init__()
            self.idx = IndexSetStageCallTest._Writer(buf)

        def forward(self, x):
            return self.idx(x)

    def _fc(self):
        fc = types.ModuleType("vllm.forward_context")
        fc.set_forward_context = TM._set_fc
        return mock.patch.dict(sys.modules, {"vllm.forward_context": fc})

    def test_stage_call_canonicalises_the_rows_of_its_own_call(self):
        import cases_vllm as CV
        import layer_capture as LC
        buf = torch.full((8, 4), 7, dtype=torch.int32)
        layer = self._L(buf)
        env = CV.LayerEnv.__new__(CV.LayerEnv)
        env.vllm_config = TM._cfg()
        env.index_set_state = {}
        CV.index_set_hooks(layer, {"buf": buf}, {"buf": {"writers": ["idx"], "width": 4}}, LC,
                           log=open(os.devnull, "w"), state=env.index_set_state)
        layer(torch.zeros(1, 2))                       # a layer call with one token (e.g. the profile run)
        with self._fc():
            with env.forward_context(None, num_tokens=3):
                layer.idx(torch.zeros(3, 2))           # the stage: the writer alone, 3 tokens
        self.assertEqual(buf[:3].tolist(), [[0, 1, 2, 3]] * 3)
        # a decode batch: one token per sequence
        kv = types.SimpleNamespace(seq_lens=torch.tensor([5, 6]), cache=None, md=None, slots=None)
        env.attn, env.layer_name = types.SimpleNamespace(), "L"
        buf.fill_(7)
        layer(torch.zeros(1, 2))
        with self._fc():
            with env.forward_context(kv):
                layer.idx(torch.zeros(2, 2))
        self.assertEqual(buf[:2].tolist(), [[0, 1, 2, 3]] * 2)

    def test_stage_call_after_a_layer_call_through_layerenv_build(self):
        """Hooks installed by LayerEnv.build itself (no ``state=`` argument): a one-token layer call, then the
        writer alone under the env's forward context for 3 tokens -> rows [:3] canonical (before the fix the
        hooks used the last layer call's n=1 and left rows 1-2 in the writer's order)."""
        import test_index_set_canonical as TIC

        class _Desc(TIC._Indexer):
            def forward(self, x):
                n, k = x.shape[0], self.buf.shape[1]
                for r in range(n):
                    self.buf[r] = torch.arange(k - 1, -1, -1, dtype=self.buf.dtype) * 3 + r   # descending
                return x

        class _DescLayer(TIC._IdxLayer):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self.attn.indexer = _Desc(self.topk_buf)

        with tempfile.TemporaryDirectory() as root:
            task = TIC.ReplayHookTest._task(None, root)
            env, _ = TIC.ReplayHookTest._build(None, task, _DescLayer)
            TIC.ReplayHookTest._outs(None, env, n=1)                    # a layer call with one token
            buf = env.layer.topk_buf
            k = buf.shape[1]
            with TM._fake_vllm(TM._cfg()):
                with env.forward_context(None, num_tokens=3):
                    env.layer.attn.indexer(torch.ones(3, 4))           # the stage: the writer alone
        want = [[r + 3 * c for c in range(k)] for r in range(3)]
        self.assertEqual(buf[:3].tolist(), want)

    def test_without_a_declaration_nothing_changes(self):
        import cases_vllm as CV
        env = CV.LayerEnv.__new__(CV.LayerEnv)
        env.vllm_config = TM._cfg()
        env.index_set_state = {}
        with self._fc():
            with env.forward_context(None, num_tokens=3):
                pass
        self.assertEqual(env.index_set_state, {})


# ---------------------------------------------------------------------------------------------------------
# B2: LAYER under the compare form ``carried``
# ---------------------------------------------------------------------------------------------------------

T, H, S_, E, TP = 3, 8, 4, 6, 2
TIE = 1e-3


def _carried_meta(router=True):
    cmp = {"form": "carried", "outputs": [
        {"arg": 0, "name": "x", "rule": "own", "unit": 2.0 ** -8},
        {"arg": 2, "name": "residual", "rule": "increment", "unit": 2.0 ** -8,
         "base": {"module": "fold", "call": 0, "out": 0}},
        {"arg": 3, "name": "post", "rule": "own", "unit": 2.0 ** -24}]}
    if router:
        cmp.update(branch=0, router={"module": "gate", "input_boundary": "ffn", "topk": 2, "scoring": "softmax",
                                     "n_group": 0, "topk_group": 0, "tie_rel": TIE})
    io = {"args": [{"name": "x", "index": 0, "role": "carried", "out": 0},
                   {"name": "positions", "index": 1, "role": "context", "sub": "positions"},
                   {"name": "residual", "index": 2, "role": "carried", "out": 1},
                   {"name": "post", "index": 3, "role": "carried", "out": 2}],
          "outputs": [{"arg": 0}, {"arg": 2}, {"arg": 3}]}
    return {"tp": TP, "tol": 0.02, "compare": cmp, "io": io,
            "numerics": {"baseline_noise": {"max_rel_err": 0.0}}}


def _write_carried_task(task, steps=2):
    g = torch.Generator().manual_seed(3)
    W = torch.zeros(E, H)
    W[:, 0] = torch.tensor([3.0, 2.0, 2.0 + 1e-6, 0.0, -1.0, -2.0])   # token 0: 2nd / 3rd choice tie
    W[:, 1] = torch.tensor([3.0, 1.0, 0.0, -1.0, -2.0, -3.0])
    W[:, 2] = torch.tensor([0.0, 3.0, -1.0, 1.0, -2.0, -3.0])
    per_rank = [[] for _ in range(TP)]
    for i in range(steps):
        x = torch.randn(T, H, generator=g).to(torch.bfloat16)
        res = torch.randn(T, S_, H, generator=g).to(torch.bfloat16)
        post = torch.rand(T, S_, 1, generator=g)
        base = (res.float() * 1.1).to(torch.bfloat16)                  # the native fold of the inputs
        inc = 0.01 * torch.randn(T, S_, H, generator=g)
        res_out = (base.float() + inc).to(torch.bfloat16)
        h = torch.eye(T, H).to(torch.bfloat16)                         # router input: token t -> column t
        x_out = torch.randn(T, H, generator=g).to(torch.bfloat16)
        post_out = torch.rand(T, S_, 1, generator=g)
        for r in range(TP):
            per_rank[r].append({
                "args": [x.clone(), torch.tensor([10 + i] * T), res.clone(), post.clone()], "kwargs": {},
                "out": [x_out.clone(), res_out.clone(), post_out.clone()], "extra": {},
                "boundaries": {"fold": [{"args": [res.clone(), post.clone()], "kwargs": {},
                                         "out": [base.clone(), post.clone()]}],
                               "ffn": [{"args": [h.clone()], "kwargs": {}, "out": x_out.clone()}]}})
    for d in ("reference_io", "layer_weights"):
        os.makedirs(os.path.join(task, d), exist_ok=True)
    for r in range(TP):
        torch.save({"layer": "m:L", "steps": per_rank[r]}, os.path.join(task, "reference_io", f"rank{r}.pt"))
        torch.save({"params": {"gate.weight": W.clone()}, "buffers": {}, "attrs": {}, "deep": {}},
                   os.path.join(task, "layer_weights", f"rank{r}.pt"))


def _layer_fn(perturb=None, order=None, drop=None):
    """LAYER stand-in: per rank the captured outputs in float64, ``perturb(rank, k, step) -> delta``."""
    def fn(S, i):
        for r in S.ranks:
            outs = S.step(r, i)["out"]
            ks = order or range(len(outs))
            for k in ks:
                if drop is not None and k == drop:
                    continue
                ref = outs[k].double() + (perturb(r, k, S.step(r, i)) if perturb else 0.0)
                yield r, ("x", "residual", "post")[k], ref, outs[k]
    return fn


class _CarriedTask:
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.task = os.path.join(self.root, "layers", "c_task")
        os.makedirs(self.task)
        _write_carried_task(self.task)
        self.meta = _carried_meta()
        CS._write_json(os.path.join(self.task, "meta.json"), self.meta)

    def tearDown(self):
        shutil.rmtree(self.root)

    def S(self):
        return CS.Session(self.task)


@unittest.skipUnless(HAVE_TORCH, "torch")
class CarriedLayerTest(_CarriedTask, unittest.TestCase):
    def by_hand(self, S, i, rank, refs):
        st = S.step(rank, i)
        base = S.boundary(rank, i, "fold")["out"][0]
        h = S.boundary(0, i, "ffn")["args"][0].double()
        gap = LCMP.router_gaps(h @ S.w(0, "gate.weight").double().t(), topk=2, scoring="softmax")
        return LCMP.carried_err(refs, st["out"], (base, gap, None), self.meta["compare"], tie_rel=TIE)

    def test_measured_is_the_unittests_carried_error(self):
        # the residual ref off by half of what the layer adds: small against the stream, large against the increment
        def perturb(r, k, st):
            if k != 1:
                return 0.0
            base = st["boundaries"]["fold"][0]["out"][0].double()
            return 0.5 * (st["out"][1].double() - base) * (1.0 if r == 0 else 2.0)
        S = self.S()
        res = CS.run_layer(S, _layer_fn(perturb), 1.0, [0, 1])
        self.assertEqual(res["errors"], [])
        self.assertEqual(res["cases"], 2)
        want = []
        for i in (0, 1):
            per = []
            for r in S.ranks:
                st = S.step(r, i)
                refs = [o.double() + perturb(r, k, st) for k, o in enumerate(st["out"])]
                per.append(self.by_hand(S, i, r, refs)[0])
            want.append(max(per))
        self.assertAlmostEqual(res["max_err"], max(want), places=12)
        self.assertGreater(res["max_err"], 0.3)
        self.assertEqual(res["worst"]["rank"], 1)
        self.assertEqual(res["worst"]["output"], "layer (carried)")
        # the per-output max_rel_err (the form-less judgement) would not see it
        per_output = CS.run_check(S, _layer_fn(perturb), lambda n: {"tol": 1.0}, [0, 1])
        self.assertLess(per_output["max_err"], 0.05)
        self.assertFalse(CS.run_layer(S, _layer_fn(perturb), 0.02, [0])["ok"])

    def test_exact_reference_passes_and_outputs_are_matched_by_identity(self):
        S = self.S()
        res = CS.run_layer(S, _layer_fn(order=[2, 0, 1]), 0.02, [0, 1])
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["max_err"], 0.0)
        bad = CS.run_layer(S, _layer_fn(drop=2), 0.02, [0])
        self.assertFalse(bad["ok"])
        self.assertIn("every one of the layer's 3 outputs", bad["errors"][0])

    @staticmethod
    def _tie_perturb(r, k, st):
        d = torch.zeros(st["out"][k].shape, dtype=torch.float64)
        if k == 0:
            d[0] = 5.0                                                  # token 0: gap below tie_rel
        return d

    @staticmethod
    def _with_routing(fn, swap):
        """``fn`` plus a ROUTER_TOPK item: the captured routing (token t -> column t of W; token 0 picks
        expert 2 by 1e-6 over expert 1), token 0's 2nd choice swapped for its 3rd when ``swap`` (the other
        side of its near tie)."""
        def g(S, i):
            yield from fn(S, i)
            ids = torch.tensor([[0, 2], [0, 1], [1, 3]])
            if swap:
                ids[0, 1] = 1
            yield 0, CS.ROUTER_TOPK, ids, None
        return g

    def test_a_near_tie_token_is_not_judged_only_where_the_reference_routed_otherwise(self):
        S = self.S()
        res = CS.run_layer(S, self._with_routing(_layer_fn(self._tie_perturb), swap=True), 0.02, [0, 1])
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["tie_tokens"], 2)                          # one per step
        self.assertEqual(res["tie_steps"], [{"step": 0, "near_tie": 1, "not_compared": 1},
                                            {"step": 1, "near_tie": 1, "not_compared": 1}])
        self.meta = _carried_meta(router=False)
        CS._write_json(os.path.join(self.task, "meta.json"), self.meta)
        self.assertGreater(CS.run_layer(self.S(), _layer_fn(self._tie_perturb), 0.02, [0])["max_err"], 1.0)

    def test_a_near_tie_token_routed_as_captured_or_unreported_is_judged(self):
        # T6c2 review: skipping every near-tie token left the branch of a one-token step unchecked
        S = self.S()
        for fn in (_layer_fn(self._tie_perturb), self._with_routing(_layer_fn(self._tie_perturb), swap=False)):
            res = CS.run_layer(S, fn, 0.02, [0, 1])
            self.assertFalse(res["ok"], res)
            self.assertGreater(res["max_err"], 1.0)
            self.assertEqual(res["tie_tokens"], 0)
            self.assertEqual([t["step"] for t in res["tie_steps"]], [0, 1])
            self.assertEqual([f["step"] for f in res["failures"]], [0, 1])

    def test_a_wrong_branch_on_every_near_tie_step_fails(self):
        # the reviewer's case on a one-token layer: x := -3x on the near-tie steps, everything else exact
        def perturb(r, k, st):
            d = torch.zeros(st["out"][k].shape, dtype=torch.float64)
            if k == 0:
                d[0] = -4.0 * st["out"][0][0].double()
            return d
        S = self.S()
        res = CS.run_layer(S, _layer_fn(perturb), 0.02, [0, 1])
        self.assertFalse(res["ok"])
        self.assertEqual(len(res["failures"]), 2)
        self.assertEqual(res["tie_tokens"], 0)
        # identity on the same steps passes
        self.assertTrue(CS.run_layer(S, _layer_fn(), 0.02, [0, 1])["ok"])

    def test_router_topk_item_is_not_an_output(self):
        S = self.S()
        res = CS.run_layer(S, self._with_routing(_layer_fn(order=[2, 0, 1]), swap=False), 0.02, [0])
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["max_err"], 0.0)
        bad = CS.run_layer(S, lambda S_, i: list(_layer_fn()(S_, i)) + [(0, CS.ROUTER_TOPK, torch.zeros(3, 5), None)],
                           0.02, [0])
        self.assertFalse(bad["ok"])
        self.assertIn(CS.ROUTER_TOPK, bad["errors"][0])

    def test_captured_topk_is_the_router_inputs(self):
        S = self.S()
        ids = CS.captured_topk(S, 0, self.meta["compare"], T)
        self.assertEqual(sorted(ids[1].tolist()), [0, 1])
        self.assertEqual(sorted(ids[2].tolist()), [1, 3])
        self.assertEqual(sorted(ids[0].tolist()), [0, 2])               # the near tie: 2 by 1e-6 over 1

    def test_aux_is_the_native_sides(self):
        S = self.S()
        aux = CS.carried_aux(S, 0, self.meta["compare"], rank=1)
        self.assertEqual(len(aux), 3)
        self.assertIs(aux[0], S.boundary(1, 0, "fold")["out"][0])
        self.assertLess(float(aux[1][0]), TIE)
        self.assertGreater(float(aux[1][1:].min()), TIE)
        self.assertIsNone(aux[2])
        # a base without a module is the paired input
        cmp = json.loads(json.dumps(self.meta["compare"]))
        del cmp["outputs"][1]["base"]
        self.assertIs(CS.carried_aux(S, 0, cmp, rank=0)[0], S.step(0, 0)["args"][2])

    def test_other_forms_unchanged(self):
        S = self.S()
        S.meta = dict(S.meta, compare=None)
        res = CS.run_layer(S, _layer_fn(), 0.02, [0])
        self.assertEqual(res["cases"], 3 * TP)                          # per output and rank, as before


@unittest.skipUnless(HAVE_TORCH, "torch")
class CarriedCalibrateTest(_CarriedTask, unittest.TestCase):
    RECORDS = {"drop_sink": {"min_failing_err": 0.05, "checks": ["eager"], "bug": "x",
                             "case_errors": {"eager": {"a": 0.05, "b": 0.3}, "random": {"r": 0.01}},
                             "nonfinite_cases": {}},
               "skip_ar": {"min_failing_err": 1.2, "checks": ["eager"], "bug": "y",
                           "case_errors": {"eager": {"a": 1.2}}, "nonfinite_cases": {}}}

    def setUp(self):
        super().setUp()
        self.contract = os.path.join(self.task, "contract")
        os.makedirs(self.contract)
        for n in self.RECORDS:
            os.makedirs(os.path.join(self.task, "controls", n))
        CS._write_json(os.path.join(self.task, "controls", "controls.json"),
                       {n: {"checks": ["eager"], "bug": r["bug"]} for n, r in self.RECORDS.items()})
        self.meta["numerics"]["negative_controls"] = json.loads(json.dumps(self.RECORDS))
        CS._write_json(os.path.join(self.task, "meta.json"), self.meta)
        CS._write_json(os.path.join(self.contract, "stages.json"), {
            "numerics": {"layer_derived": 0.05},
            "stages": [{"id": "all", "numerics": {"tol": 0.05}, "inputs": [], "outputs": [{"name": "x"}]}]})
        with open(os.path.join(self.contract, "ref_stages.py"), "w") as fh:
            fh.write("def LAYER(S, i):\n"
                     "    for r in S.ranks:\n"
                     "        o = S.step(r, i)['out']\n"
                     "        base = S.boundary(r, i, 'fold')['out'][0].double()\n"
                     "        yield r, 'x', o[0].double(), o[0]\n"
                     "        yield r, 'residual', o[1].double() + 0.02 * (o[1].double() - base), o[1]\n"
                     "        yield r, 'post', o[2].double(), o[2]\n"
                     "CHECKS = {}\nSTAGE_IO = {}\n")
        sys.modules.pop("ref_stages", None)

    def test_offline_records_accept_the_carried_form(self):
        self.assertEqual(CS.offline_records(self.meta), self.RECORDS)
        self.assertIsNone(CS.offline_records(dict(self.meta, compare={"form": "other"})))

    def test_calibrate_reads_the_margin_off_the_carried_records(self):
        with mock.patch.object(CS, "_verify") as verify, \
                mock.patch.object(CS.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="", stderr="")):
            c = CS.cmd_calibrate(self.task, self.contract, write=True)
        verify.assert_not_called()
        self.assertTrue(c["ok"], c["problems"])
        self.assertIn("offline", c["margin"])
        self.assertIn("carried", c["margin"])
        self.assertTrue(0.005 < c["derivation"]["measured"] < 0.02, c["derivation"])   # 2% of the increment
        self.assertEqual(sorted(c["caught_at_margin"]), ["drop_sink", "skip_ar"])
        self.assertEqual(c["rerecord"], "offline")
        meta = json.load(open(os.path.join(self.task, "meta.json")))
        self.assertAlmostEqual(meta["tol"], c["layer_tol"], places=6)


class PerCacheKVWriteDeclTest(unittest.TestCase):
    LAY = {"kv_strides": {"page": 64, "head": 32, "pos": 2, "v_offset": 0}, "kv_fmt": "bf16", "kv_heads": 1,
           "qk": 2, "v": 0, "block_size": 4}

    def problems(self, extra):
        S = types.SimpleNamespace(extra=lambda r, i: extra)
        k = torch.zeros(1, 1, 2, dtype=torch.float64)
        io = {"kv": True, "kv_ref": lambda S, i, X, r: (k, None)}
        return CS.kv_write_problems({"kv_write": {"layout": self.LAY, "numerics": {"tol": 0.1}}}, io, S, 0, {}, 0,
                                    torch)

    @unittest.skipUnless(HAVE_TORCH, "torch")
    def test_a_kv_write_on_a_per_cache_layer_fails(self):
        self.assertEqual(self.problems({"kv_window": [], "layer_name": "a.attn"}), [])
        p = self.problems({"kv_caches": [{"key": "a.attn"}, {"key": "a.attn.swa"}, {"key": "z", "status": "no_cache"}]})
        self.assertEqual(len(p), 1)
        self.assertIn("['a.attn', 'a.attn.swa']", p[0])
        self.assertIn("kv_write_skip", p[0])
        self.assertEqual(len(self.problems({"layer_name": "a.swa", "registered_by_prefix": True})), 1)


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------------------------------------------------
# B3: the native dir of a stage root imports what a drafted ref_stages.py imports
# ---------------------------------------------------------------------------------------------------------

@unittest.skipUnless(HAVE_TORCH, "torch")
class NativeDirImportsTest(unittest.TestCase):
    """A drafted ref_stages.py of a kv stage imports ``layer_capture`` (``LC.kv_entries``); the stage task
    process loads it from R/_native/<v>/ (on sys.path) without the scripts dir."""

    def setUp(self):
        import test_stage_scaffold as TSS
        self.TSS = TSS
        self.stages = types.MethodType(TSS.T.ContractStageTest.stages, self)
        self.refs = types.MethodType(TSS.T.ContractStageTest.refs, self)
        TSS.StageScaffoldTest.setUp(self)
        path = os.path.join(self.contract, "ref_stages.py")
        with open(path) as fh:
            src = fh.read()
        with open(path, "w") as fh:
            fh.write("import layer_capture as LC\n" + src)

    def tearDown(self):
        self.TSS.StageScaffoldTest.tearDown(self)

    def test_native_dir_loads_a_ref_stages_that_reads_cache_records(self):
        import subprocess
        b = self.TSS.SS.build(self.task, self.contract, self.sroot)
        native = b["stages"][0]["native_dir"]
        self.assertTrue(os.path.isfile(os.path.join(native, "layer_capture.py")))
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import contract_stage as CS; "
                "_, m = CS.load_contract(sys.argv[1]); print(m.LC.kv_entries.__name__)")
        r = subprocess.run([sys.executable, "-I", "-c", code, native], capture_output=True, text=True,
                           env=dict(os.environ, HIP_VISIBLE_DEVICES="-1"), cwd=tempfile.gettempdir())
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        self.assertEqual(r.stdout.strip(), "kv_entries")
        self.assertEqual(self.TSS.SS.stale_pins(b), [])

    def test_native_dir_resolves_the_framework_of_a_checkpoint_weights_task(self):
        # Session.weights of a UT-lite checkpoint-weights task imports frameworks from the native dir (no scripts dir)
        import subprocess
        b = self.TSS.SS.build(self.task, self.contract, self.sroot)
        native = b["stages"][0]["native_dir"]
        self.assertTrue(os.path.isfile(os.path.join(native, "frameworks.py")))
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import contract_stage as CS, os; "
                "sys.path.insert(0, os.path.dirname(os.path.abspath(CS.__file__))); import frameworks; "
                "print(frameworks.name_of({'framework': {'name': 'vllm'}}))")
        r = subprocess.run([sys.executable, "-I", "-c", code, native], capture_output=True, text=True,
                           env=dict(os.environ, HIP_VISIBLE_DEVICES="-1"), cwd=tempfile.gettempdir())
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        self.assertEqual(r.stdout.strip(), "vllm")
