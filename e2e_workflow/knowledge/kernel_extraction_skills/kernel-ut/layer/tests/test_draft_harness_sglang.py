"""MKDRAFT3 G3 (follow-up): examples/sglang/hooks/draft_harness_sglang.py (the shim's HARNESS, WRITTEN FOR SGLang
ca4bedfffa, never run on a GPU) on CPU:

* the vehicle through the REAL G1 cut (tools/prune_checkpoint.prune(..., draft=True) on a synthetic checkpoint), its
  result mapped by draft_capture_sglang.vehicle_map;
* the engine: the serve flags' speculative settings must be the task's draft; the capture plan (cycles, accept
  patterns, recorded sub-steps) and its reference index (mt_cases.ref_index_problems);
* the cycle driver over a fake draft worker (the recorder records exactly the plan's steps, phase-filtered);
* everything unverifiable refuses before any GPU work (ready / replay / call / call_native / draft_carry / probe
  pools); BATCH_READS == the fields the ca4 draft worker reads (derived from the source);
* the probe <-> hook contract against the LA probe (judge/probe.py "Drafter phases"): hook_sequences on the adopted
  shim (probe_sequences through the harness ProbeEnv) passes draft_seq_problems, and draft_run_seq runs a cycled
  sequence through the shim's call / call_native / draft_seed / draft_carry / draft_bind on fakes.
Fails on f908c1b5 (no harness)."""
import ast
import importlib.util
import json
import os
import shutil
import sys
import types

import pytest

import draft_fixture as DF

torch = pytest.importorskip("torch")

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(LAYER, "examples")
HARN = os.path.join(EX, "sglang", "hooks", "draft_harness_sglang.py")
SHIM = os.path.join(EX, "sglang_dsa_draft", "sglang_draft", "layer_hooks.py")
LA = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(LAYER))))),
                  "kernel_workflow", "layer_author")
CA4 = os.environ.get("MK_SGLANG_CA4_SRC",
                     "/nfs/data/dev_ji/avo/monokernel_dev/_scratch/w300_eval/src/sglang_ca4bedfffa/python")
sys.path.insert(0, os.path.join(LAYER, "judge"))
import ut_gates as U  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


SERVE = ["--tensor-parallel-size", "2", "--speculative-algorithm", "EAGLE", "--speculative-num-steps", "5",
         "--speculative-eagle-topk", "1", "--speculative-num-draft-tokens", "6"]


@pytest.fixture()
def task(tmp_path):
    """An adopted drafter task: hooks/ (package + drafter extras + the G1 cut), the shim, meta, cases.json, facts."""
    vh = _load("_t_dh_vh", os.path.join(LAYER, "tools", "vendor_hooks.py"))
    t = tmp_path / "task"
    t.mkdir()
    M = DF.load_mt()
    meta = DF.meta(M)
    meta.update(framework={"name": "sglang"}, tp=1, regime={"serve_flags": list(SERVE), "env": {}})
    (t / "meta.json").write_text(json.dumps(meta))
    vh.vendor("sglang", str(t / "hooks"), draft=True)
    shutil.copy(os.path.join(LAYER, "tools", "prune_checkpoint.py"), t / "hooks")
    shutil.copy(SHIM, t / "layer_hooks.py")
    man = {"seed": 0, "layer_cases": [M.make_case(e["phase"], e["R"], e["Q"], e["ctx_list"], steps=7, seeds=[k])
                                      for k, e in enumerate(M.deploy_grid(meta))]}
    (t / "cases.json").write_text(json.dumps(man))
    (t / "facts").mkdir()
    (t / "facts" / "draft.json").write_text(json.dumps(DF.facts(meta, M)))
    before = set(sys.modules)
    yield t, meta, man, M
    for k in set(sys.modules) - before:
        sys.modules.pop(k, None)


def _H(t):
    return _load(f"_t_dh_h_{abs(hash(str(t)))}", str(t / "hooks" / "draft_harness_sglang.py"))


# ------------------------------------------------------------------------------------------------ vehicle (real G1)

def test_vehicle_is_the_real_g1_cut(task, tmp_path):
    import test_tools_prune_draft as TP
    t, meta, _, _ = task
    H = _H(t)
    model = TP.make_model(tmp_path)
    info = H.vehicle(dict(meta, model_path=str(model)), str(tmp_path / "cache"))
    assert info["draft_layer"] == {"src": TP.N, "dst": 4} and info["num_hidden_layers"] == 4
    cfg = json.load(open(os.path.join(info["model_dir"], "config.json")))
    assert cfg["num_hidden_layers"] == 4
    body = {"draft_layer_ids": [4], "hidden": {}, "target_num_hidden_layers": 4}
    got = H.dc().vehicle_map(body, info)                  # the live layer id is the renamed one
    assert got["draft_layer_ids"] == [TP.N] and got["hidden"]["vehicle_layers"] == [0, 1, 2, 3]
    bad = TP.make_model(tmp_path, name="Model-NoDraft", draft_layers=())  # no draft layer: G1 refuses, the harness passes it on
    with pytest.raises(Exception, match="draft"):
        H.vehicle(dict(meta, model_path=str(bad)), str(tmp_path / "cache2"))
    with pytest.raises(H.dc().fw().DraftError, match="meta.model_path"):
        H.vehicle(dict(meta, model_path=str(tmp_path / "none")), str(tmp_path / "cache3"))


# ------------------------------------------------------------------------------------------------ engine + plan

def test_engine_kwargs_require_the_task_draft(task):
    t, meta, _, _ = task
    H = _H(t)
    parse = lambda flags, model: ({"tp_size": 2, "speculative_algorithm": "EAGLE"}, [])     # noqa: E731
    eng = H.engine_kwargs(meta, "/veh", parse=parse)
    assert eng["model_path"] == "/veh"
    for flags, needle in ((["--tensor-parallel-size", "2"], "no speculative"),
                          ([x if x != "5" else "4" for x in SERVE], "speculative"),
                          (SERVE[:-4] + ["--speculative-eagle-topk", "2", "--speculative-num-draft-tokens", "6"],
                           "speculative")):
        m2 = dict(meta, regime={"serve_flags": flags})
        with pytest.raises(H.dc().fw().DraftError, match=needle):
            H.engine_kwargs(m2, "/veh", parse=parse)
    with pytest.raises(H.dc().fw().DraftError, match="does not know"):
        H.engine_kwargs(meta, "/veh", parse=lambda f, m: ({}, ["--bogus"]))
    with pytest.raises(H.dc().fw().DraftError, match="separate draft checkpoint"):
        H.engine_kwargs(meta, "/veh", parse=lambda f, m: ({"speculative_draft_model_path": "/other"}, []))
    # MKDRAFT5: the deployment record (regime.engine) adds its harness keys; a record that disagrees is refused
    m3 = dict(meta, regime=dict(meta["regime"], engine={"tp_size": 2, "speculative_algorithm": "EAGLE",
                                                        "context_length": 8496, "model_path": "/orig"}))
    eng = H.engine_kwargs(m3, "/veh", parse=parse)
    assert eng["context_length"] == 8496 and eng["model_path"] == "/veh" and eng["tp_size"] == 2
    m4 = dict(meta, regime=dict(meta["regime"], engine={"tp_size": 4}))
    with pytest.raises(H.dc().fw().DraftError, match="stale deployment record"):
        H.engine_kwargs(m4, "/veh", parse=parse)


def test_capture_plan_and_reference_index(task):
    t, meta, man, M = task
    H = _H(t)
    plan = H.capture_plan(meta, man)
    assert [e["sig"] for e in plan] == [c["sig"] for c in man["layer_cases"]]
    Q, chain = meta["mt"]["draft"]["q_per_req"], meta["mt"]["draft"]["chain"]
    for e in plan:
        rec = H.recorded_subs(e)
        assert len(rec) == e["steps"] == 7 and {s["phase"] for s in rec} == {e["phase"]}
        assert [cy["pattern"] for cy in e["cycles"]][:2] == ["all", "one"]          # every accept pattern used
        for a, b in zip(e["cycles"], e["cycles"][1:]):
            assert b["prefix"] == [p + x for p, x in zip(a["prefix"], a["accept"])]
        assert e["cycles"][0]["prefix"] == e["ctx_list"]
        n = len(e["cycles"])
        assert n == (7 if e["phase"] == "draft_extend" else -(-7 // chain))
    ref = {"steps": [None] * sum(e["steps"] for e in plan), M.REF_KEY: H.ref_index(plan)}
    assert M.ref_index_problems(ref, man) == []
    assert all(x["T"] == x["R"] * x["Q"] for x in ref[M.REF_KEY])
    with pytest.raises(H.dc().fw().DraftError, match="accept_patterns"):
        H.capture_plan(json.loads(json.dumps(meta).replace('"accept_patterns": ["all", "one"]',
                                                             '"accept_patterns": []')), man)
    assert Q == 6


# ------------------------------------------------------------------------------------------------ cycle driver

class _FakeSched:
    """SGLang's Scheduler as the generator drives it (ca4 order, observed on GPU in MKDRAFT4 x1e): a prefill batch
    (target + the draft extend after the prefill, ForwardMode.EXTEND, seed selected per request), then per decode
    iteration the draft chain of the open cycle (seq_lens = the chain base P + a on every step), the target verify
    (greedy accept from the verify logits: through ``draft_worker._target_worker.forward_batch_generation``) and the
    DRAFT_EXTEND_V2 of the verify rows (seq_lens P + Q). A request finishes once it produced max_new_tokens."""

    def __init__(self, nx, TC, vocab=50):
        self.nx, self.TC, self.V = nx, TC, vocab
        self.waiting_queue, self.running_batch, self.last_batch = [], None, None
        tw = types.SimpleNamespace(model_config=types.SimpleNamespace(vocab_size=vocab))
        tw.forward_batch_generation = lambda *a, **k: types.SimpleNamespace(logits_output=types.SimpleNamespace(
            next_token_logits=torch.randn(k["forward_batch"].input_ids.shape[0], vocab, generator=self.g)))
        self.draft_worker = types.SimpleNamespace(_target_worker=tw, _draft_worker=types.SimpleNamespace(
            speculative_num_draft_tokens=TC.Q))
        self.g = torch.Generator().manual_seed(7)

    def handle_generate_request(self, req):
        req.made = 0
        req.finished = lambda: req.made >= req.sampling_params.max_new_tokens
        self.waiting_queue.append(req)

    def get_next_batch_to_run(self, running_batch, last_batch):
        from test_draft_capture_sglang import _Mode
        if self.waiting_queue:
            b = types.SimpleNamespace(forward_mode=_Mode("EXTEND"), reqs=list(self.waiting_queue), kind="prefill")
            self.waiting_queue = []
        elif running_batch is not None and running_batch.reqs:
            b = types.SimpleNamespace(forward_mode=_Mode("DECODE"), reqs=list(running_batch.reqs), kind="decode")
        else:
            b = None
        return types.SimpleNamespace(running_batch=self.running_batch, batch_to_run=b)

    def _call(self, mode, pos, sl, si, R):
        from test_draft_capture_sglang import _Mode
        fb = types.SimpleNamespace(forward_mode=_Mode(mode), spec_info=si, seq_lens=torch.tensor(sl), batch_size=R,
                                   reuse_dsa_topk_indices=mode == "DECODE")
        return self.nx(None, torch.tensor(pos), fb, input_embeds=torch.randn(len(pos), self.TC.H, generator=self.g))

    def run_batch(self, b):
        from test_draft_capture_sglang import _Spec
        TC, R, Q, W = self.TC, len(b.reqs), self.TC.Q, self.TC.W
        if b.kind == "prefill":
            L = [len(r.input_ids) for r in b.reqs]
            sel = [sum(L[:r + 1]) - 1 for r in range(R)]
            si = _Spec(hidden_states=torch.randn(sum(L), TC.H, generator=self.g), dsa_seed_topk_select=sel,
                       dsa_seed_topk_capture=torch.zeros(R, W, dtype=torch.int32), num_front_tokens=0)
            post = self._call("EXTEND", [j for n in L for j in range(n)], L, si, R)
            self.st = {"base": L, "seed": si.dsa_seed_topk_capture.clone(), "h": post[torch.tensor(sel)]}
            for r in b.reqs:
                r.made += 1
            return None
        st, h = self.st, self.st["h"]
        for j in range(1, TC.CHAIN + 1):
            h = self._call("DECODE", [x - 1 + j for x in st["base"]], st["base"],
                           _Spec(hidden_states=h, dsa_topk_indices=st["seed"]), R)
        dt = torch.randint(0, self.V, (R * Q,), generator=self.g)
        lo = self.draft_worker._target_worker.forward_batch_generation(
            is_verify=True, forward_batch=types.SimpleNamespace(input_ids=dt)).logits_output.next_token_logits
        am, d = lo.argmax(-1).view(R, Q), dt.view(R, Q)
        acc = []
        for r in range(R):
            a = 1
            while a < Q and int(am[r, a - 1]) == int(d[r, a]):
                a += 1
            acc.append(a)
        P = st["base"]
        sel = [r * Q + a - 1 for r, a in enumerate(acc)]
        esi = _Spec(hidden_states=torch.randn(R * Q, TC.H, generator=self.g), num_accept_tokens=torch.tensor(acc),
                    num_front_tokens=0, select_index=None, dsa_seed_topk_capture=torch.zeros(R * Q, W, dtype=torch.int32))
        post = self._call("DRAFT_EXTEND_V2", [p + j for p in P for j in range(Q)], [p + Q for p in P], esi, R)
        self.st = {"base": [p + a for p, a in zip(P, acc)], "seed": esi.dsa_seed_topk_capture[torch.tensor(sel)],
                   "h": post[torch.tensor(sel)]}
        for r, a in zip(b.reqs, acc):
            r.made += a
        return None

    def process_batch_result(self, b, res):
        left = [r for r in b.reqs if r.made < r.sampling_params.max_new_tokens]
        self.running_batch = types.SimpleNamespace(reqs=left)


def _fake_io(monkeypatch):
    class SamplingParams:
        def __init__(self, **kw):
            self.__dict__.update(kw)

        def normalize(self, tok):
            return None

        def verify(self, vocab):
            return None

    class Req(types.SimpleNamespace):
        pass

    for name, attrs in (("sglang.srt.managers.io_struct", {"TokenizedGenerateReqInput": Req}),
                        ("sglang.srt.sampling.sampling_params", {"SamplingParams": SamplingParams})):
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(**attrs))


def test_run_plan_drives_the_scheduler_and_records_the_plan(task, monkeypatch):
    """MKDRAFT4: the generator runs SGLang's own scheduler loop (fake here, in ca4's observed order); VerifySteer
    makes the verify accept the planned a_r; the recorder records exactly the plan's reference sub-steps (an extend
    entry: each cycle's extend; a decode entry: the next iteration's chain), each checked against the plan."""
    import test_draft_capture_sglang as TC
    t, _, _, M = task
    H = _H(t)
    meta = TC._meta(M)
    man = {"seed": 0, "inputs": {"tokens": {"kind": "random_ids", "lo": 1, "hi": 50}},
           "layer_cases": [M.make_case("draft_extend", 2, TC.Q, [5, 30], steps=3, seeds=[0]),
                           M.make_case("draft_decode", 2, 1, [5, 30], steps=3, seeds=[1])]}
    meta["mt"]["draft"]["accept_patterns"] = ["all", "one"]
    plan = H.capture_plan(meta, man)
    DC = H.dc()
    p = t / "_fake_nx.py"
    p.write_text(TC.ENTRY_SRC)
    nx = _load("_t_dh_fake_nx", str(p)).FakeNextN(torch.nn.Parameter(torch.zeros(10, TC.H)))
    _fake_io(monkeypatch)
    rec = DC.DraftRecorder(nx, Q=TC.Q, chain=TC.CHAIN, reuse=True, width=TC.W, count_probe=TC._probe).install()
    sched = _FakeSched(nx, TC)
    assert H.run_plan(sched, plan, rec, man, log=lambda s: None) == 6
    rec.remove()
    assert [r["phase"] for r in rec.rows] == ["draft_extend"] * 3 + ["draft_decode"] * 3
    assert rec.prefill_cycles == 4 and rec.sem == {"draft_extend": {"prefix_plus_q"}, "draft_decode": {"chain_base"}}
    tw = sched.draft_worker._target_worker
    assert not hasattr(tw.forward_batch_generation, "__self__")        # the steer is removed after the run
    # a plan whose accept the framework would not produce is refused (the planned positions are checked)
    rec2 = DC.DraftRecorder(nx, Q=TC.Q, chain=TC.CHAIN, reuse=True, width=TC.W, count_probe=TC._probe).install()
    bad = json.loads(json.dumps(plan[:1]))
    bad[0]["cycles"][1]["subs"][0]["positions"] = [x + 1 for x in bad[0]["cycles"][1]["subs"][0]["positions"]]
    with pytest.raises(DC.fw().DraftError, match="planned"):
        H.run_plan(_FakeSched(nx, TC), bad, rec2, man, log=lambda s: None)
    rec2.remove()


def test_verify_steer_accepts_the_planned_counts():
    """The steered logits make greedy acceptance give exactly a_r (rows j < a_r - 1 predict draft j + 1, row a_r - 1
    not the next draft)."""
    H = _load("_t_dh_h_steer", HARN)
    Q, V = 6, 40
    dt = torch.tensor([[3, 5, 5, 7, 9, 11], [1, 2, 2, 2, 2, 2]])
    tw = types.SimpleNamespace()
    tw.forward_batch_generation = lambda *a, **k: types.SimpleNamespace(logits_output=types.SimpleNamespace(
        next_token_logits=torch.zeros(12, V)))       # argmax 0 everywhere: the bonus may collide with a draft token
    st = H.VerifySteer(tw, Q)
    for acc in ([6, 1], [1, 6], [3, 4]):
        st.accept = acc
        lo = tw.forward_batch_generation(is_verify=True, forward_batch=types.SimpleNamespace(input_ids=dt.view(-1)))
        am = lo.logits_output.next_token_logits.argmax(-1).view(2, Q)
        got = []
        for r in range(2):
            a = 1
            while a < Q and int(am[r, a - 1]) == int(dt[r, a]):
                a += 1
            got.append(a)
        assert got == acc
    st.accept = None
    out = tw.forward_batch_generation(is_verify=True, forward_batch=types.SimpleNamespace(input_ids=dt.view(-1)))
    assert float(out.logits_output.next_token_logits.abs().sum()) == 0.0       # not steered without a plan
    st.remove()
    assert tw.forward_batch_generation.__name__ == "<lambda>"


def test_count_probe_measures_the_rule():
    """count_probe reruns the native decoder: an extra valid entry beyond min(pos + 1, W) changes the output of a
    valid_entries decoder, not of a by-position one; an unreproducible rerun is refused; no qualifying row -> None."""
    H = _load("_t_dh_h_cp", HARN)
    W = 8
    seed = torch.tensor([[0, 1, 2, -1, -1, -1, -1, -1], [0, 1, -1, -1, -1, -1, -1, -1]], dtype=torch.int32)

    def by_valid(s):
        return (s >= 0).sum(1, keepdim=True).float().expand(2, 4).clone()

    def by_pos(s):
        cnt = torch.tensor([[4], [3]])
        return ((s >= 0) & (torch.arange(W)[None, :] < cnt)).sum(1, keepdim=True).float().expand(2, 4).clone()
    info = {"positions": [3, 2], "seed": seed, "R": 2, "width": W, "pad": -1}
    assert H.count_probe(dict(info, rerun=by_valid)) == "valid_entries"
    assert H.count_probe(dict(info, rerun=by_pos)) == "by_position"
    n = iter(range(100))
    with pytest.raises(Exception, match="not deterministic"):
        H.count_probe(dict(info, rerun=lambda s: by_valid(s) + next(n)))
    assert H.count_probe(dict(info, positions=[7, 7], rerun=by_valid)) is None    # pos + 1 == W: not measurable


def test_replay_pieces_still_refuse(task):
    t, meta, _, _ = task
    H = _H(t)
    assert H.ready() is True
    with pytest.raises(H.Unverified, match="replay"):
        H.setup(None, meta, 0, 1, recorder=None)
    for name in ("call", "call_native", "draft_carry"):
        with pytest.raises(NotImplementedError, match=name):
            getattr(H, name)(None)
    assert H.DRIVES == ("variant_grid", "num_reqs") and callable(H.count_probe) and H.probe_live is None


def test_batch_reads_are_the_ca4_source():
    root = os.path.join(CA4, "sglang", "srt", "speculative")
    if not os.path.isdir(root):
        pytest.skip(f"no SGLang ca4bedfffa source tree at {CA4}")
    H = _load("_t_dh_reads", HARN)

    def fns(path):
        t = ast.parse(open(path).read())
        out = {}
        for n in t.body:
            if isinstance(n, ast.ClassDef):
                out.update({f"{n.name}.{f.name}": f for f in n.body if isinstance(f, ast.FunctionDef)})
            elif isinstance(n, ast.FunctionDef):
                out[n.name] = n
        return out
    have = {**fns(os.path.join(root, "eagle_worker_v2.py")), **fns(os.path.join(root, "eagle_worker_common.py"))}
    for fn, args in H.BATCH_READS.items():
        f = have[fn]
        for arg, want in args.items():
            got = sorted({n.attr for n in ast.walk(f) if isinstance(n, ast.Attribute)
                          and isinstance(n.value, ast.Name) and n.value.id == arg})
            assert tuple(got) == want, (fn, arg, got)
    for mod, names in H.SGLANG_READS.items():
        assert all(n in have for n in names), (mod, names)


# ------------------------------------------------------------------------------------------------ pure hand-over

def test_draft_bind_seed_and_probe_env(task):
    t, meta, _, _ = task
    H = _H(t)
    fb = types.SimpleNamespace(seq_lens=torch.tensor([5, 30]), spec_info=types.SimpleNamespace(), mk_kv="KV")
    a = [None, None, torch.tensor([7, 31]), None]
    step = {"args": (a, {"forward_batch": fb}, "KV"), "T": 2}
    seed = torch.zeros(2, 2048, dtype=torch.int32)
    carry = {"hidden_prev": torch.ones(2, 4), "input_embeds": torch.zeros(2, 4), "seed_topk": seed}
    assert H.draft_bind(step, carry) is None
    assert a[0] is carry["input_embeds"] and a[1] is carry["hidden_prev"] and a[3] is seed
    assert fb.spec_info.dsa_topk_indices is seed
    assert fb.spec_info.hidden_states is carry["hidden_prev"]
    # kfix m5: without a seed (no seed reuse) the carried h still replaces the captured spec_info.hidden_states
    stale = torch.full((2, 4), 9.0)
    fb2 = types.SimpleNamespace(seq_lens=torch.tensor([5, 30]), spec_info=types.SimpleNamespace(hidden_states=stale),
                                mk_kv="KV")
    a2 = [None, None, torch.tensor([7, 31]), None]
    nos = {"hidden_prev": torch.ones(2, 4), "input_embeds": torch.zeros(2, 4)}
    assert H.draft_bind({"args": (a2, {"forward_batch": fb2}, "KV"), "T": 2}, nos) is None
    assert fb2.spec_info.hidden_states is nos["hidden_prev"] and a2[3] is None
    assert not hasattr(fb2.spec_info, "dsa_topk_indices")
    fb3 = types.SimpleNamespace(seq_lens=torch.tensor([5, 30]), spec_info=None, mk_kv="KV")
    with pytest.raises(H.dc().fw().DraftError, match="no spec_info"):
        H.draft_bind({"args": ([None, None, torch.tensor([7, 31]), None], {"forward_batch": fb3}, "KV"), "T": 2}, nos)
    with pytest.raises(H.dc().fw().DraftError, match="no hidden_prev"):
        H.draft_bind(step, {"input_embeds": 1})
    with pytest.raises(H.dc().fw().DraftError, match="args are not"):
        H.draft_bind({"args": ([1], {}, None)}, carry)
    out = (torch.ones(6, 4), None, torch.zeros(6, 2048, dtype=torch.int32))
    assert H.draft_seed({"T": 6}, out, 2048) is out[2]
    with pytest.raises(H.dc().fw().DraftError, match="seed_out"):
        H.draft_seed({"T": 6}, out[:2], 2048)
    with pytest.raises(H.dc().fw().DraftError, match="W 1024"):
        H.draft_seed({"T": 6}, out, 1024)
    env = H.ProbeEnv(types.SimpleNamespace(meta=meta, steps=4), str(t))
    assert env.seq_lens_semantics == DF.SEQ_LENS             # read from facts/draft.json, per phase (MKDRAFT5-1)
    assert env.positions_of(a, {"forward_batch": fb}) == [7, 31] and env.seq_lens_of(a, {"forward_batch": fb}) == [5, 30]
    assert env.kv_of(a, {"forward_batch": fb}) == "KV"
    with pytest.raises(H.Unverified):
        env.draft_kv([5], 6)
    os.unlink(t / "facts" / "draft.json")
    with pytest.raises(H.dc().fw().DraftError, match="seq_lens_semantics"):
        H.ProbeEnv(types.SimpleNamespace(meta=meta), str(t))


# ------------------------------------------------------------------------------------------------ the LA probe contract

class _Live:
    """The probe env's live pools / batches stand-in (what probe_live gives): one KV object, a forward_batch per
    sub-step on ARGS_LAYOUT with the seq_lens the facts' semantics ask for (MKDRAFT5-1: per phase, DF.SEQ_LENS:
    extend P + Q, chain step j position - j + 1)."""

    def draft_kv(self, prefix, spare):
        return {"pool": torch.zeros(4)}

    def draft_args(self, sub, kv):
        T = len(sub["positions"])
        sl = DF.load_mt().draft_seq_lens(sub["phase"], DF.SEQ_LENS[sub["phase"]], sub["positions"], sub["R"],
                                         sub.get("step"))
        fb = types.SimpleNamespace(seq_lens=torch.tensor(sl), spec_info=types.SimpleNamespace(), mk_kv=kv)
        seed = torch.zeros(T, 2048, dtype=torch.int32) if sub["phase"] == "draft_decode" else None
        return [torch.ones(T, 4), torch.ones(T, 4), torch.tensor(sub["positions"]), seed], {"forward_batch": fb}


def _layer(args):
    a, kw, kv = args
    T = int(a[2].shape[0])
    own = torch.arange(2048, dtype=torch.int32).repeat(T, 1)
    return (a[0] + a[1], torch.zeros(T, 4), own)


@pytest.fixture()
def probe_mod():
    df = _load("_t_dh_direct_fakes", os.path.join(LA, "tests", "direct_fakes.py"))
    with df.judge_modules() as (_, pb):
        yield pb


def test_la_probe_hook_sequences_and_run_on_the_shim(task, probe_mod, monkeypatch):
    t, meta, _, _ = task
    pb = probe_mod
    shim = _load(f"_t_dh_shim_{abs(hash(str(t)))}", str(t / "layer_hooks.py"))
    H = shim._hook_module(shim.HARNESS)
    assert not pb._draft_calls_missing(ast.parse((t / "layer_hooks.py").read_text()))   # static: every hook call
    rk = types.SimpleNamespace(cases=shim, h=None, meta=meta, rank=0, world=1, task=str(t))
    # unverified pools: the probe BLOCKS each drafter phase with the harness's reason (never a pass)
    seqs, blocked = pb.hook_sequences(rk, ["draft_extend", "draft_decode"], 8, 4)
    assert not seqs and set(blocked) == {"draft_extend", "draft_decode"}
    assert all("draft_kv" in w for w in blocked.values()), blocked
    # with the live pools (fake) the shim's sequences pass the probe's own checks (draft_seq_problems)
    monkeypatch.setattr(H, "probe_live", lambda env: _Live())
    seqs, blocked = pb.hook_sequences(rk, ["draft_extend", "draft_decode"], 8, 4)
    assert not blocked, blocked
    assert set(seqs) == set(pb.DRAFT_SEQS)
    assert all(s["draft"]["seed_width"] == 2048 and s["draft"]["seed_reuse"] for q in seqs.values() for s in q)
    # a contract with a kv_write layout: candidate steps need their KV window (probe_seq_draft.build asks the
    # env's window_of); the harness's ProbeEnv takes it from the live pools (draft_window), else the probe blocks
    _, blocked = pb.hook_sequences(rk, ["draft_extend", "draft_decode"], 8, 4, lay=object())
    assert "without its KV window" in blocked.get("draft_extend", ""), blocked
    win = _Live()
    win.draft_window = lambda a, kw: [{"seq_len": int(p) + 1, "first_block": 0, "base": 0, "n": int(p) + 1}
                                      for p in a[2]]
    monkeypatch.setattr(H, "probe_live", lambda env: win)
    got, blocked = pb.hook_sequences(rk, ["draft_extend", "draft_decode"], 8, 4, lay=object())
    assert not blocked and all(s["window"] for q in got.values() for s in q if s["draft"]["runs"] == "candidate")
    monkeypatch.setattr(H, "probe_live", lambda env: _Live())
    # draft_run_seq through the shim's hand-over (call / call_native on fakes; draft_seed / draft_bind the harness's)
    monkeypatch.setattr(shim, "_C", types.SimpleNamespace(call=_layer))     # the replay's call (setup made it)
    monkeypatch.setattr(H, "call_native", _layer)
    monkeypatch.setattr(H, "draft_carry", lambda step, out: {"hidden_prev": out[0], "input_embeds": out[0] * 0})

    class Probe:
        def begin(self):
            pass

        def take(self):
            return {"ports": {}, "info": {}, "error": 0, "sites": {}}

    monkeypatch.setattr(pb, "probe_call", lambda cases, probe, st, bs, lay: (cases.call(st["args"]) and None) or {
        "src": None, "width": 1, "ports": {}, "info": {}, "error_word": 0, "sites": {}, "kv": None, "exception": None})
    calls, natives, stop = pb.draft_run_seq(shim, Probe(), "dd_cycle_cached", seqs["dd_cycle_cached"], 0, bool)
    assert not stop and not [n for n in natives if n.get("exception")], natives
    dec = [c for c in calls if c["draft"]["phase"] == "draft_decode"]
    assert dec and all(tuple(c["seed_in"].shape[1:]) == (2048,) for c in dec)
    # the seed the decode got is the extend's capture at r * Q + a_r - 1 (the probe's row map over draft_seed)
    ext = seqs["dd_cycle_cached"][0]
    assert dec[0]["seed_in"].shape[0] == len(ext["draft"]["accept_counts"])


def test_contract_gap_probed_phase_subset(task, probe_mod, monkeypatch):
    """FINDING (reported, not fixed here): the probe judges ``runs`` against the phases IT probes (hook_sequences'
    ``phases``), probe_seq_draft marks ``runs`` from meta.mt.phases; the probe's hook env carries only the current
    ``phase``, not that set. Probing a subset of a two-phase drafter's phases (e.g. a hand-back whose contract keeps
    draft_extend only) therefore BLOCKS (never passes): the hook cannot know which phases run native."""
    t, meta, _, _ = task
    pb = probe_mod
    shim = _load(f"_t_dh_shim2_{abs(hash(str(t)))}", str(t / "layer_hooks.py"))
    monkeypatch.setattr(shim._hook_module(shim.HARNESS), "probe_live", lambda env: _Live())
    rk = types.SimpleNamespace(cases=shim, h=None, meta=meta, rank=0, world=1, task=str(t))
    env = pb.hook_env(rk, "draft_extend", 4)
    assert not hasattr(env, "phases")
    _, blocked = pb.hook_sequences(rk, ["draft_extend"], 8, 4)
    assert "the probe runs it native" in blocked.get("draft_extend", ""), blocked
