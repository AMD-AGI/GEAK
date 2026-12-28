"""probe (DG-9, J-P3, J-P6) on CPU: the Judge on recorded calls, the hook sequences, the rank-side KV recording."""
import ast
import json
import os
import types

import pytest

import direct_fakes as F

torch = pytest.importorskip("torch")

REFS = '''import torch
STAGE_IO = {
    "a": {"ref": lambda S, key, X, r: (X[r]["a_in"].double() * 2,)},
    "b": {"ref": lambda S, key, X, r: (X[r]["a_out"].double() + 1,)},
}
'''
STAGES = {"stages": [
    {"id": "a", "inputs": [{"name": "a_in", "dtype": "fp32", "shape": "[w,4]"}],
     "outputs": [{"name": "a_out", "dtype": "fp32", "shape": "[w,4]"}], "numerics": {"a_out": {"tol": 0.01}}},
    {"id": "b", "inputs": [{"name": "a_out", "dtype": "fp32", "shape": "[w,4]"}],
     "outputs": [{"name": "b_out", "dtype": "fp32", "shape": "[w,4]"}], "numerics": {"b_out": {"tol": 0.01}}},
]}


@pytest.fixture
def mods():
    with F.judge_modules() as m:
        yield m


@pytest.fixture
def setup(mods, tmp_path):
    dg, pb = mods
    task = F.make_task(str(tmp_path))
    c = os.path.join(str(tmp_path), "contract")
    F.write(os.path.join(c, "stages.json"), json.dumps(STAGES))
    F.write(os.path.join(c, "ref_stages.py"), REFS)
    return pb, task, c


def _call(seq="single", step=0, rep=0, x=None, a_out=None, b_out=None, blocks=1, ports=None):
    x = torch.arange(4.0).reshape(1, 4) if x is None else x
    a_out = x * 2 if a_out is None else a_out
    b_out = a_out + 1 if b_out is None else b_out
    return {"seq": seq, "step": step, "repeat": rep, "src": None, "width": 1, "exception": None, "error_word": 0,
            "sites": {}, "kv": None, "info": {"blocks": blocks},
            "ports": ports if ports is not None else {"a": {"a_in": x, "a_out": a_out}, "b": {"a_out": a_out,
                                                                                            "b_out": b_out}}}


def _recs(calls, blocks="1", seqs=None):
    seqs = {"single": 2, "cached": 4, "fresh": 4} if seqs is None else seqs
    return {"tp": 1, "configs": [{"blocks": blocks, "ranks": {0: {"calls": calls, "exit": 0, "sequences": seqs}}}]}


def _judge(pb, task, c, recs, **kw):
    return pb.judge(task, recs, c, None, **kw)


def test_categories_unchanged(mods, old_tree):
    _, pb = mods
    sp = ast.parse(open(os.path.join(old_tree, "kernel_workflow/layer/scripts/stage_probe.py")).read())
    ns = {}
    for n in sp.body:
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("CATEGORIES", "FIRST_STEP"):
            exec(compile(ast.Module(body=[n], type_ignores=[]), "sp", "exec"), ns)
    assert pb.CATEGORIES == ns["CATEGORIES"] and pb.FIRST_STEP == ns["FIRST_STEP"]


def test_settings_not_lowerable(mods):
    _, pb = mods
    C = json.load(open(os.path.join(F.JUDGE, "CONSTANTS.json")))
    assert (pb.DEFAULT_STEPS, pb.DEFAULT_REPEATS, pb.DEFAULT_BLOCKS) == (C["PROBE_STEPS"], C["PROBE_REPEATS"],
                                                                        C["PROBE_BLOCKS"]) == (4, 3, "1,7,all")
    import inspect
    assert not {"steps", "repeats", "blocks"} & set(inspect.signature(pb.run).parameters)
    with pytest.raises(SystemExit):
        pb.main(["rank", "--task", "/x", "--out", "/y", "--steps", "1"])


def test_all_correct_passes(setup):
    pb, task, c = setup
    calls = [_call(s, k) for s in ("single", "cached", "fresh") for k in range(4)]
    r = _judge(pb, task, c, _recs(calls), steps=4, jp6={"decode": {"written": 8, "changed": True, "err": 1.0}})
    assert r["ok"], r["problems"]
    assert r["stages"]["a"]["local"]["ok"] and r["sequences"] == {"single": 2, "cached": 4, "fresh": 4}
    r = _judge(pb, task, c, _recs(calls, seqs={"single": 2, "cached": 4}), steps=4)
    assert not r["ok"] and r["category"] == "contract" and r["j_p6"]


def test_local_compare_uses_ref_lib_compare(setup, monkeypatch):
    pb, task, c = setup
    seen = []
    import ref_lib
    orig = ref_lib.compare

    def spy(g, r, n):
        seen.append(n)
        return orig(g, r, n)
    monkeypatch.setattr(ref_lib, "compare", spy)
    bad = _call(a_out=torch.arange(4.0).reshape(1, 4) * 2.5)
    r = _judge(pb, task, c, _recs([bad]))
    assert seen and not r["ok"] and r["category"] == "stage_numerics"
    assert r["first_failure"]["stage"] == "a"


def test_nondeterministic_is_finding(setup):
    pb, task, c = setup
    x = torch.arange(4.0).reshape(1, 4)
    c0 = _call(x=x, rep=0)
    c1 = _call(x=x, rep=1, a_out=x * 2 * (1 + 1e-4), b_out=x * 2 * (1 + 1e-4) + 1)
    r = _judge(pb, task, c, _recs([c0, c1]))
    assert r["ok"] and r["findings"][0]["category"] == "nondeterministic"


def test_race_when_repeats_differ_and_wrong(setup):
    pb, task, c = setup
    x = torch.arange(4.0).reshape(1, 4)
    r = _judge(pb, task, c, _recs([_call(x=x, rep=0), _call(x=x, rep=1, a_out=x * 3)]))
    assert r["category"] == "handoff_race"


def test_missing_port_is_probe_ports(setup):
    pb, task, c = setup
    call = _call(ports={"a": {"a_in": torch.ones(1, 4)}})
    r = _judge(pb, task, c, _recs([call]))
    assert r["category"] == "probe_ports" and "a.a_out" in r["problems"][0]


def test_accumulation_threshold_1_25(setup):
    pb, task, c = setup
    Cn = pb.Contract(c)
    J = pb.Judge(Cn, None, {"tol": 0.01}, {})
    for last, hit in ((0.0125, True), (0.01249, False)):
        J.findings, J.problems = [], []
        J.accumulation({"configs": [{"blocks": "1", "chain": {"fresh": {0: {"b": 0.01}, 3: {"b": last}}}}]})
        assert bool(J.findings) is hit


def test_j_p3_dtype_shape(setup):
    pb, task, c = setup
    call = _call()
    call["ports"]["a"]["a_out"] = call["ports"]["a"]["a_out"].to(torch.float16)
    probs = pb.j_p3_problems(pb.Contract(c), _recs([call]))
    assert len(probs) == 1 and "dtype float16 != declared fp32" in probs[0] and probs[0].startswith("probe_ports:")
    call = _call()
    call["ports"]["b"]["b_out"] = torch.ones(1, 5)
    assert "5 elements != declared shape [w,4]" in pb.j_p3_problems(pb.Contract(c), _recs([call]))[0]


def test_j_p3_carries_state(setup):
    pb, task, c = setup
    fam = {"probe_hints": [{"name": "topk", "carries": ["deferred_state.prev_topk_indices"]}]}
    assert pb.j_p3_problems(pb.Contract(c), _recs([_call()]), fam)[0].startswith(
        "probe_ports: J-P3: the family's probe hint 'topk' carries")
    ok = {"probe_hints": [{"name": "x", "carries": ["state.a_in"]}]}
    assert pb.j_p3_problems(pb.Contract(c), _recs([_call()]), ok) == []


def test_j_p3_bare_group_carry_expands_to_the_family_members(setup):
    # MKE2E-3 (T03 dsv4_hc_vllm): a bare 'deferred_state' carry (F-L9 accepts it: family.py names) means every
    # member of state.deferred_state.inputs; each member must be a stage input port (stricter than the bare word)
    pb, task, c = setup
    fam = {"state": {"deferred_state": {"inputs": {"a_in": ["T", 4], "a_out": ["T", 4]}}},
           "probe_hints": [{"name": "mhc_pre", "carries": ["deferred_state"]}]}
    assert pb.j_p3_problems(pb.Contract(c), _recs([_call()]), fam) == []
    fam["state"]["deferred_state"]["inputs"]["res_mix"] = ["T", 4]
    probs = pb.j_p3_problems(pb.Contract(c), _recs([_call()]), fam)
    assert len(probs) == 1 and "'mhc_pre' carries 'deferred_state.res_mix'" in probs[0]
    empty = {"state": {}, "probe_hints": [{"name": "h", "carries": ["deferred_state"]}]}
    assert pb.j_p3_problems(pb.Contract(c), _recs([_call()]), empty)[0].startswith(
        "probe_ports: J-P3: the family's probe hint 'h' carries 'deferred_state'")


def test_j_p3_optional_deferred_state_absent_from_the_iface_is_not_required(setup):
    # MKE2E-4 (T07 sglang_dsa_decoder): the family declares deferred_state optional; a layer whose frozen iface has
    # no deferred input (state.deferred null: it computes its own top-k) cannot carry it, so the hint does not apply
    pb, task, c = setup
    fam = {"state": {"deferred_state": {"inputs": {"prev_topk_indices": ["T", 8]}, "optional": True}},
           "probe_hints": [{"name": "topk", "carries": ["deferred_state.prev_topk_indices"]}]}
    assert pb.j_p3_problems(pb.Contract(c), _recs([_call()]), fam, iface={"state": {"deferred": None}}) == []
    # present in the iface -> still required (unchanged); not optional -> still required (unchanged)
    with_in = {"state": {"deferred": {"inputs": {"prev_topk_indices": [1, 8]}}}}
    assert pb.j_p3_problems(pb.Contract(c), _recs([_call()]), fam, iface=with_in)
    fam["state"]["deferred_state"]["optional"] = False
    assert pb.j_p3_problems(pb.Contract(c), _recs([_call()]), fam, iface={"state": {"deferred": None}})
    fam["state"]["deferred_state"]["optional"] = True
    assert pb.j_p3_problems(pb.Contract(c), _recs([_call()]), fam)       # no iface given: unchanged (required)


def test_sgl_page_layout_mla_value_view_is_a_latent_cache():
    # MKE2E-4 (T07): SGLang MLATokenToKVPool.get_value_buffer is kv_buffer[..., :kv_lora_rank], a view inside the K
    # row: one latent row per token (v 0), not a separate V pool
    import probe as pb
    kb = torch.zeros(10, 1, 576, dtype=torch.uint8)
    vb = kb[..., :512]
    lay = pb.sgl_page_layout(kb, vb, "fp8_e4m3fnuz")
    assert (lay["kv_heads"], lay["qk"], lay["v"]) == (1, 576, 0) and lay["kv_strides"]["page"] == 576
    pages = pb._sgl_pages(kb, vb, torch.tensor([1, 2]))
    assert tuple(pages.shape) == (2, 1, 1, 576)
    sep = torch.zeros(10, 2, 128, dtype=torch.uint8), torch.zeros(10, 2, 128, dtype=torch.uint8)   # MHA: unchanged
    lay = pb.sgl_page_layout(*sep, "fp8_e4m3fnuz")
    assert (lay["qk"], lay["v"]) == (128, 128) and tuple(pb._sgl_pages(*sep, torch.tensor([0])).shape) == (1, 2, 1, 256)


def test_j_p3_fails_an_otherwise_passing_probe(setup):
    pb, task, c = setup
    call = _call()
    call["ports"]["a"]["a_in"] = call["ports"]["a"]["a_in"].double()
    r = _judge(pb, task, c, _recs([call]))
    assert not r["ok"] and r["category"] == "probe_ports" and r["j_p3"]


def test_j_p6_missing_fresh(mods):
    _, pb = mods
    probs = pb.j_p6_problems({"single": 2, "cached": 4}, 4, ("decode",))
    assert probs == ["contract: J-P6: phase decode: the hook gave no fresh sequence"]
    probs = pb.j_p6_problems({"single": 2, "cached": 3, "fresh": 4}, 4, ("decode", "target_verify"))
    assert "cached has 3 step(s), the probe needs 4" in probs[0] and any("tv_fresh" in p for p in probs)


def test_j_p6_reseeding_fresh_refused(mods):
    _, pb = mods
    assert pb.j_p6_problems({}, 0, (), {"decode": {"written": 16, "changed": False, "err": 0.0}})[0].startswith(
        "contract: J-P6: phase decode: the fresh sequence does not read its own earlier writes")
    assert "wrote no state" in pb.j_p6_problems({}, 0, (), {"decode": {"written": 0, "changed": True}})[0]
    assert pb.j_p6_problems({}, 0, (), {"decode": {"written": 16, "changed": True, "err": 3.0}}) == []


def _fake_layer(reads_state):
    """A one-pool 'layer': writes x into slot t, returns x + (state[t-1] if reads_state)."""
    class KV:
        def __init__(self):
            self.cache = torch.zeros(4, 2)
            self.slots = torch.tensor([0])
            self.seq_lens = torch.tensor([1])

    kv = KV()

    def call(args):
        x, t = args[0]
        kv.cache[t] = x
        prev = kv.cache[t - 1] if (reads_state and t > 0) else torch.zeros(2)
        return x + prev

    seq = [{"args": ((torch.tensor([1.0, 2.0]) * (t + 1), t), {}, kv), "src": None, "window": None} for t in range(2)]
    return call, seq, kv


@pytest.mark.parametrize("reads,changed", [(True, True), (False, False)])
def test_j_p6_fresh_dependence_core(mods, reads, changed):
    _, pb = mods
    outs = []
    for poison in (False, True):
        call, seq, kv = _fake_layer(reads)
        pools = pb._state_tensors(pb._kv_of(seq[0]["args"]))
        before = [pb._bytes(t).clone() for t in pools]
        call(seq[0]["args"])
        if poison:
            assert sum(pb._poison_written(t, b) for t, b in zip(pools, before)) > 0
        outs.append(pb._flat_outs(call(seq[1]["args"])))
    err = pb._out_change(outs[0], outs[1])
    assert (err > 0.02) is changed


@pytest.mark.parametrize("dtype", ["int8", "uint8", "int16"])
def test_j_p6_poison_non_contiguous_byte_pool(mods, dtype):
    # MKE2E-1 (T16): a non-contiguous integer pool (padded block stride) is poisoned in place, exactly the bytes
    # step 0 wrote, same bytes as the contiguous path; the pool keeps its identity (no copy).
    _, pb = mods
    dt = getattr(torch, dtype)
    for contiguous in (True, False):
        base = torch.zeros(3, 1, 1, 24, dtype=dt)
        t = base if contiguous else base[..., :16]
        assert t.is_contiguous() is contiguous
        before = pb._bytes(t).clone()
        t[1, 0, 0, 2:5] = 3                          # one changed byte per element (int16: the low byte)
        assert pb._poison_written(t, before) == 3
        exp = torch.zeros_like(t)
        exp[1, 0, 0, 2:5] = 0x7F                     # int16: low byte 0x7F, high byte unchanged 0 -> 127 too
        assert torch.equal(t, exp)
        if not contiguous:
            assert bool((base[..., 16:] == 0).all())     # padding untouched


def test_hook_sequences_and_blocked(mods):
    _, pb = mods
    got = []

    def ps(env, kind, phase, steps):
        got.append((kind, phase, steps, env.n_single))
        if phase == "target_verify":
            raise NotImplementedError("decode only")
        return [{"args": ()}] * steps
    rk = types.SimpleNamespace(cases=types.SimpleNamespace(probe_sequences=ps), h=None, meta={}, rank=0, world=1,
                               task="/t")
    seqs, blocked = pb.hook_sequences(rk, ("decode", "target_verify"), 4, 2)
    assert {k: len(v) for k, v in seqs.items()} == {"single": 2, "cached": 4, "fresh": 4}
    assert "target_verify" in blocked and got[0] == ("single", "decode", 2, 2)
    rk.cases = types.SimpleNamespace()
    assert pb.hook_sequences(rk, ("decode",), 4, 2)[1]["decode"].startswith("the hook module has no probe_sequences")


def test_judge_blocked(setup):
    pb, task, c = setup
    r = _judge(pb, task, c, _recs([]), blocked={"decode": "x"})
    assert r["blocked"] and not r["ok"] and r["problems"] == ["blocked: no probe sequences for decode: x"]


def test_poison_current_slots_only(mods):
    _, pb = mods
    lay = {"kv_strides": {"page": 16, "head": 8, "pos": 4, "v_offset": 2}, "kv_fmt": "bf16", "kv_heads": 2, "qk": 2,
           "v": 2, "block_size": 2}

    class KV:
        cache = torch.zeros(3, 16, dtype=torch.bfloat16).view(torch.uint8).reshape(3, 32).clone()
        slots = torch.tensor([3])
        seq_lens = torch.tensor([4])
        block_size = 2

    kv = KV()
    seen = {}

    class Cases:
        def call(self, args):
            page = kv.cache[1].clone()
            K, V = pb.kv_read_row(page, lay, 1)
            seen["poisoned"] = bool(torch.isnan(K).all())
            K0, _ = pb.kv_read_row(kv.cache[0].clone(), lay, 1)
            seen["other_clean"] = not bool(torch.isnan(K0).any())
            pb.kv_write_row(page, lay, 1, torch.ones(2, 2, dtype=torch.float64), torch.ones(2, 2, dtype=torch.float64))
            kv.cache[1].copy_(page)

    probe = types.SimpleNamespace(begin=lambda: None, take=lambda: {"ports": {}, "info": {}, "error": 0, "sites": {}})
    case = {"args": ((), {}, kv), "src": None, "window": [{"seq_len": 4, "first_block": 0, "base": 0, "n": 2}]}
    rec = pb.probe_call(Cases(), probe, case, 2, lay)
    assert seen == {"poisoned": True, "other_clean": True}
    assert rec["kv"]["poisoned"] and rec["kv"]["slot_changed"] == [True] and rec["kv"]["outside_changed"] == 0


def test_translate_site_word(mods):
    _, pb = mods
    if not os.path.isfile(os.path.join(pb.RUNTIME_DIR, "mk_runtime", "sites.py")):
        pytest.skip("LA/runtime/mk_runtime not copied yet (WP4)")
    out = pb.translate(0, {})
    assert out is None or isinstance(out, dict)


def test_hook_phase_refusals_static(mods, tmp_path):
    _, pb = mods
    p = str(tmp_path / "h.py")
    F.write(p, "def call(a):\n    return a\n")
    assert pb.hook_phase_refusals(p, ["decode"])[0][1].endswith("defines no probe_sequences")
    F.write(p, F.HOOKS_STUB)
    assert "NotImplementedError" in pb.hook_phase_refusals(p, ["decode"])[0][1]


# new: MKDRAFT2 -- drafter phases are blocked in the judge's probe until it can run native sub-steps and hand the
# seed over. MKDRAFT3-G2: it can (test_probe_draft.py); a hook without the drafter calls (call_native, draft_seed,
# draft_carry, draft_bind) is still blocked with the reason, the target phase's sequences unchanged
@pytest.mark.parametrize("phase", ["draft_extend", "draft_decode"])
def test_drafter_phase_probe_is_blocked(mods, tmp_path, phase):
    _, pb = mods
    called = []

    def ps(env, kind, ph, steps):
        called.append(ph)
        return [{"args": (), "draft": {"runs": "candidate"}}] * steps
    rk = types.SimpleNamespace(cases=types.SimpleNamespace(probe_sequences=ps), h=None, meta={}, rank=0, world=1,
                               task="/t")
    seqs, blocked = pb.hook_sequences(rk, ("decode", phase), 4, 2)
    assert "call_native" in blocked[phase] and "draft_bind" in blocked[phase] and phase not in called
    assert {k: len(v) for k, v in seqs.items()} == {"single": 2, "cached": 4, "fresh": 4}
    p = str(tmp_path / "h.py")
    F.write(p, f"PROBE_PHASES = ('decode', {phase!r})\ndef probe_sequences(env, kind, phase, steps):\n    return []\n")
    assert [x[0] for x in pb.hook_phase_refusals(p, ["decode", phase])] == [phase]
    assert "call_native" in pb.hook_phase_refusals(p, [phase])[0][1]


# MKCORR1-1: the chain hands on an index-set output's SELECTION (the contract's _chain / _select rule), never its
# [rows, 3, N] judgment reference cast to the port dtype (that fed the next stage scores as indices: T07 / T11 / T07V
# attn chain errors 4-16 on a kernel right on every stage)
IDX_REFS = '''import torch
K = 2
BAND = 0.5


def _set(s):
    s = s.double()
    return torch.stack([s, torch.full_like(s, BAND), torch.zeros_like(s)], 1)


def _g(X, r):
    sel = X[r]["sel"].to(torch.int64)
    x = X[r]["x"].double()
    out = []
    for t in range(x.shape[0]):
        ids = sel[t][sel[t] >= 0][:K]        # a sparse-attention reference reads the valid places of its row
        out.append(x[t][ids])
    return torch.stack(out, 0)


STAGE_IO = {
    "idx": {"ref": lambda S, key, X, r: (_set(X[r]["s"]),)},
    "g": {"ref": lambda S, key, X, r: (_g(X, r),)},
}
'''
IDX_STAGES = {"stages": [
    {"id": "idx", "inputs": [{"name": "s", "dtype": "fp32", "shape": "[w,6]"}],
     "outputs": [{"name": "sel", "dtype": "int32", "shape": "[w,2]"}], "numerics": {"sel": {"index_set": True}}},
    {"id": "g", "inputs": [{"name": "x", "dtype": "fp32", "shape": "[w,6]"},
                           {"name": "sel", "dtype": "int32", "shape": "[w,2]"}],
     "outputs": [{"name": "y", "dtype": "fp32", "shape": "[w,2]"}], "numerics": {"y": {"tol": 0.01}}},
]}
IDX_X = torch.tensor([[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]])


def _real_ref_lib():
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location("ref_lib_real_mkcorr1", os.path.join(F.JUDGE, "ref_lib.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def idx_setup(mods, tmp_path, monkeypatch):
    # the stub ref_lib has no index-set judgment: index-set outputs (and the set helpers) use the judge's real ref_lib
    import sys
    dg, pb = mods
    real, stub = _real_ref_lib(), sys.modules["ref_lib"]
    plain = stub.compare
    monkeypatch.setattr(stub, "compare", lambda g, r, n: real.compare(g, r, n) if n.get("index_set") else plain(g, r, n))
    for name in ("index_set_violations", "index_set_select"):
        if hasattr(real, name):
            monkeypatch.setattr(stub, name, getattr(real, name), raising=False)
    task = F.make_task(str(tmp_path))
    c = os.path.join(str(tmp_path), "contract")
    F.write(os.path.join(c, "stages.json"), json.dumps(IDX_STAGES))
    F.write(os.path.join(c, "ref_stages.py"), IDX_REFS)
    return pb, task, c


def _idx_call(seq, step, s, sel):
    sel = torch.tensor([sel], dtype=torch.int32)
    y = IDX_X[0][sel[0].long()].reshape(1, -1)
    return {"seq": seq, "step": step, "repeat": 0, "src": None, "width": 1, "exception": None, "error_word": 0,
            "sites": {}, "kv": None, "info": {"blocks": 1},
            "ports": {"idx": {"s": torch.tensor([s]), "sel": sel}, "g": {"x": IDX_X, "sel": sel, "y": y}}}


def _idx_chain(pb, task, c, s, sel):
    calls = [_idx_call(q, k, s, sel) for q in ("single", "cached", "fresh") for k in range(4)]
    r = _judge(pb, task, c, _recs(calls), steps=4, jp6={"decode": {"written": 8, "changed": True, "err": 1.0}})
    return r, r["detail"]["configs"][0]["chain"]


def test_chain_hands_on_the_index_selection(idx_setup):
    # a kernel right on both stages (its top-2 is the reference's): the chain error of the stage after the index set
    # is the kernel's own (0), at every step of both multi-step sequences
    pb, task, c = idx_setup
    r, ch = _idx_chain(pb, task, c, [0.5, 3.0, 1.0, 2.5, 0.2, 0.1], [1, 3])
    assert r["ok"], r["problems"]
    assert not any(r["chain_adopted"].values())         # the kernel's selection is the canonical one
    for seq in ("cached", "fresh"):
        for k, errs in ch[seq].items():
            assert errs["idx"] == 0.0 and errs["g"] is not None and errs["g"] <= 0.01, (seq, k, errs)
    assert not [f for f in r["findings"] if f["category"] == "error_accumulation"]


def test_chain_adopts_a_near_tie_selection_only(idx_setup):
    pb, task, c = idx_setup
    # scores 2.0 (place 0) and 2.2 (place 2) are inside the band (0.5): the kernel's {0, 1} is a valid top-2, the
    # canonical one is {1, 2}; the chain reads the kernel's (the contract's _select adoption), so g's chain error is 0
    r, ch = _idx_chain(pb, task, c, [2.0, 3.0, 2.2, 0.1, 0.0, -1.0], [0, 1])
    assert r["ok"], r["problems"]
    assert all(e["g"] == 0.0 for q in ("cached", "fresh") for e in ch[q].values())
    assert r["chain_adopted"] and all(v == 1 for v in r["chain_adopted"].values())
    # a selection outside the band is never adopted: the local index-set judgment fails, and the chain hands on the
    # canonical selection {1, 2} (y = 20, 30 against the kernel's 20, 50)
    ref = torch.tensor([[[2.0, 3.0, 2.2, 0.1, 0.0, -1.0], [0.5] * 6, [0.0] * 6]], dtype=torch.float64)
    sel = pb.chain_index_selection(ref, torch.tensor([[1, 4]], dtype=torch.int32))
    assert sel.tolist() == [[1, 2]] and sel.dtype == torch.int64
    assert pb.chain_index_selection(ref, torch.tensor([[0, 1]], dtype=torch.int32)).tolist() == [[0, 1]]
    r, ch = _idx_chain(pb, task, c, [2.0, 3.0, 2.2, 0.1, 0.0, -1.0], [1, 4])
    assert not r["ok"] and r["category"] == "stage_numerics" and r["first_failure"]["stage"] == "idx"
    # ... and g's chain reference reads the canonical {1, 2}: y = (20, 30) against the kernel's (20, 50)
    assert all(abs(e["g"] - 20.0 / (30.0 + (0.5 * (20.0 ** 2 + 30.0 ** 2)) ** 0.5)) < 1e-9
               for q in ("cached", "fresh") for e in ch[q].values())


def test_chain_index_selection_per_head_and_shape(idx_setup):
    pb = idx_setup[0]
    # per-head selections [rows, heads, k] against [rows, heads, 3, N] (index_set_violations' other form)
    s = torch.tensor([[[1.0, 5.0, 3.0, 0.0], [4.0, 0.0, 1.0, 2.0]]], dtype=torch.float64)       # [1, 2, 4]
    ref = torch.stack([s, torch.zeros_like(s), torch.zeros_like(s)], 2)                         # [1, 2, 3, 4]
    got = torch.tensor([[[1, 2], [0, 3]]], dtype=torch.int32)
    assert pb.chain_index_selection(ref, got).tolist() == [[[1, 2], [0, 3]]]
    assert pb.chain_index_selection(ref, torch.tensor([[[0, 3], [1, 2]]], dtype=torch.int32)).tolist() == \
        [[[1, 2], [0, 3]]]
    with pytest.raises(ValueError):
        pb.chain_index_selection(ref, torch.tensor([[1, 2]], dtype=torch.int32))


def test_chain_that_raises_is_reported_not_passed(setup):
    # MKCORR1-1: a chain whose stage reference raises at some steps leaves those steps unjudged: a chain_unjudged
    # finding (before: silent); a phase-skipped stage (absent) is not one
    pb, task, c = setup
    Cn = pb.Contract(c)
    J = pb.Judge(Cn, None, {"tol": 0.01}, {})
    J.findings, J.problems = [], []
    J.accumulation({"configs": [{"blocks": "1", "chain": {"cached": {0: {"a": 0.0, "b": 0.001},
                                                                     1: {"a": None}, 2: {"a": None}}}}]})
    f = [x for x in J.findings if x["category"] == "chain_unjudged"]
    assert len(f) == 1 and f[0]["steps"] == [1, 2] and f[0]["stage"] == "a" and f[0]["seq"] == "cached"
    J.findings = []
    J.accumulation({"configs": [{"blocks": "1", "chain": {"cached": {0: {"a": 0.0}, 1: {"a": 0.0, "b": 0.001}}}}]})
    assert not J.findings
