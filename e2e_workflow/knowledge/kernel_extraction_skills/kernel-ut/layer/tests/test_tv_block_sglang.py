"""MKDRAFT3-tv: the SGLang target_verify negative controls (category ``tv_block``).

* catalogue / families: ``tv_block`` is a closed-catalogue category (judge/family.py CATALOGUE, judge/controls.py
  CATEGORIES + PHASE_AIMED); every family an SGLang target_verify task can resolve to (sglang_dsa_decoder,
  dsv4_hc_unfused_sglang, dsv4_hc_fused_sglang, decoder_residual_1pool off vLLM) requires it on a task with phase
  target_verify, and nowhere else (decode-only tasks, vLLM tasks, the drafter family: unchanged);
* bodies: examples/sglang/control_bodies_sglang.py TV_BLOCK_CONTROL_BODIES, rendered by tools/plan_controls.py
  render_control around a CPU FAKE SGLang decoder layer whose ``self_attn(positions, hidden_states, forward_batch)``
  runs a chain verify step (R x Q rows request-major, row r*Q + j sees P_r + j + 1 keys from backend metadata built
  before the layer, KV written at out_cache_loc). Each body perturbs exactly what it claims on a verify batch, is a
  no-op on a decode batch, binds the call by signature (keyword and positional calls), restores everything;
* caught: the judge's own harness checks (judge/harness_lib.py check_correct_multi / check_correct_sequence) see
  each control on target_verify cases, judge/controls.py eval_task_control passes it and category_problems is then
  satisfied; a weak control (changes nothing), a control caught only on decode cases and a missing control each
  leave a J-F5 problem (fail).
Every test fails on f908c1b5 (no tv_block category / bodies / PHASE_AIMED)."""
import importlib.util
import json
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUDGE = os.path.join(LAYER, "judge")
FAMS = os.path.join(LAYER, "families")
EX = os.path.join(LAYER, "examples", "sglang", "control_bodies_sglang.py")
TOOL = os.path.join(LAYER, "tools", "plan_controls.py")
TOL = 0.02
VERIFY_FAMILIES = ("sglang_dsa_decoder", "dsv4_hc_unfused_sglang", "dsv4_hc_fused_sglang", "decoder_residual_1pool")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def CB():
    return _load("_t_tvb_cb", EX)


@pytest.fixture(scope="module")
def P():
    return _load("_t_tvb_pc", TOOL)


@pytest.fixture(scope="module")
def C():
    return _load("_t_tvb_controls", os.path.join(JUDGE, "controls.py"))


@pytest.fixture(scope="module")
def F():
    return _load("_t_tvb_family", os.path.join(JUDGE, "family.py"))


@pytest.fixture(scope="module")
def H():
    return _load("_t_tvb_harness_lib", os.path.join(JUDGE, "harness_lib.py"))


@pytest.fixture(scope="module")
def MT():
    return _load("_t_tvb_mt_cases", os.path.join(JUDGE, "mt_cases.py"))


# ---------------------------------------------------------------------------------------------------------------
# catalogue + families
# ---------------------------------------------------------------------------------------------------------------

def _env(F, phases, fw="sglang"):
    meta = {"phases": list(phases)}
    if fw is not None:
        meta["framework"] = {"name": fw}
    return {"task": dict(meta, phases=F.task_phases(meta)), "iface": {}, "cfg": None, "facts": {}, "steps": [],
            "layer_index": 3}


def _tvb_req(fam):
    return [r for r in fam["negative_controls"]["required_categories"]
            if isinstance(r, dict) and r.get("category") == "tv_block"]


def test_catalogue(C, F):
    assert "tv_block" in F.CATALOGUE and C.category_ok("tv_block")
    assert C.CATEGORIES["tv_block"] == ("tv_block_*",)
    assert C.PHASE_AIMED == {"tv_block": "target_verify"}
    # the vLLM tv categories are untouched
    assert C.CATEGORIES["tv"] == ("tv_skip_last_kv_slot", "tv_decode_metadata")
    assert C.CATEGORIES["tv_state"] == ("tv_state_accepted", "tv_state_columns")


@pytest.mark.parametrize("fid", VERIFY_FAMILIES)
def test_family_requires_tv_block_on_sglang_verify(F, fid):
    fam = F.load_family(os.path.join(FAMS, f"{fid}.json"))
    req = _tvb_req(fam)
    assert len(req) == 1 and not req[0].get("record_only")
    when = req[0]["when"]
    assert F.eval_expr(when, _env(F, ["decode", "target_verify"])) is True
    assert F.eval_expr(when, _env(F, ["target_verify"])) is True
    assert not F.eval_expr(when, _env(F, ["decode"]))
    if fid == "decoder_residual_1pool":     # the one family both frameworks use: vLLM verify keeps its tv rule only
        assert not F.eval_expr(when, _env(F, ["decode", "target_verify"], fw="vllm"))
        assert F.eval_expr(when, _env(F, ["decode", "target_verify"], fw=None)) is True     # unknown: fail closed
    ids = {c["id"]: c for c in fam["negative_controls"]["controls"] if c["category"] == "tv_block"}
    assert set(ids) == {"tv_block_pos0", "tv_block_skip_last_slot"}
    assert ids["tv_block_pos0"]["checks"] == ["eager", "sequence"]
    assert ids["tv_block_skip_last_slot"]["checks"] == ["sequence"]
    assert all(c["kind"] != "custom" for c in ids.values())   # no control_body hook demanded of a task (U-L1)


def test_no_other_family_has_tv_block(F):
    for fn in sorted(os.listdir(FAMS)):
        if not fn.endswith(".json") or fn == "family.schema.json" or fn[:-5] in VERIFY_FAMILIES:
            continue
        d = json.load(open(os.path.join(FAMS, fn)))
        nc = d.get("negative_controls") or {}
        assert not [r for r in nc.get("required_categories") or []
                    if (r if isinstance(r, str) else r.get("category")) == "tv_block"], fn
        assert not [c for c in nc.get("controls") or [] if c.get("category") == "tv_block"], fn


def test_bodies_contract(CB, P, monkeypatch):
    assert set(CB.TV_BLOCK_CONTROL_BODIES) == set(CB.TV_BLOCK_CHECKS) == set(CB.TV_BLOCK_BUGS) == \
        {"tv_block_pos0", "tv_block_skip_last_slot"}
    others = set(CB.CONTROL_BODIES) | set(CB.PLAN_BODIES) | set(getattr(CB, "DRAFT_CONTROL_BODIES", {}))
    assert not set(CB.TV_BLOCK_CONTROL_BODIES) & others
    monkeypatch.delenv("MK_CONTROLS_FW_DIR", raising=False)
    P._FW_CACHE.clear()
    mod = P.framework_controls("sglang")["module"]
    for kind, body in mod.TV_BLOCK_CONTROL_BODIES.items():
        compile(P.render_control("m.x:L", kind, "custom", "b", "", bodies={"custom": body}), kind, "exec")


# ---------------------------------------------------------------------------------------------------------------
# a CPU fake of an SGLang verify step
# ---------------------------------------------------------------------------------------------------------------

FAKE_SRC = '''
import math
import torch
from torch import nn

D = 8
SLOTS_PER_REQ = 64
PAGE = 4


def rope(x, pos):
    half = x.shape[-1] // 2
    inv = 1.0 / (100.0 ** (torch.arange(half, dtype=torch.float64) / half))
    ang = pos.to(torch.float64)[:, None] * inv[None, :]
    c, s = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


class _Core(nn.Module):
    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.wq, self.wk, self.wv, self.wo = (nn.Parameter(torch.randn(D, D, generator=g) / math.sqrt(D))
                                              for _ in range(4))
        self.pool = torch.zeros(4 * SLOTS_PER_REQ, 2 * D)     # token pool: one row per token slot (K | V)
        self.pages = torch.zeros(4 * SLOTS_PER_REQ // PAGE, PAGE)   # a page-level side cache (index-K like)
        self.seen_positions = []

    def run(self, positions, x, fb):
        self.seen_positions.append(positions.clone())
        q = rope(x @ self.wq, positions)
        k = rope(x @ self.wk, positions)
        v = x @ self.wv
        loc = fb.out_cache_loc.long()
        self.pool[loc] = torch.cat((k, v), -1)
        self.pages[loc // PAGE, loc % PAGE] = k[:, 0]
        out = torch.empty_like(x)
        for t in range(x.shape[0]):      # the backend's metadata (built before the layer): row t sees kv_lens[t] keys
            slots = fb.req_to_token[fb.row_req[t], :fb.kv_lens[t]]
            kv = self.pool[slots]
            a = torch.softmax((q[t] @ kv[:, :D].T) / math.sqrt(D), -1)
            out[t] = a @ kv[:, D:]
        return out @ self.wo


class Attn(_Core):
    def forward(self, positions, hidden_states, forward_batch, zero_allocator=None):
        return self.run(positions, hidden_states, forward_batch)


class AttnX(_Core):
    def forward(self, x, positions, forward_batch, x_quant=None):
        return self.run(positions, x, forward_batch)


class Layer(nn.Module):
    """DeepseekV2DecoderLayer-like: self.self_attn(positions=..., hidden_states=..., forward_batch=...)."""

    def __init__(self):
        super().__init__()
        self.self_attn = Attn()

    def forward(self, positions, hidden_states, forward_batch, residual=None):
        h = self.self_attn(positions=positions, hidden_states=hidden_states, forward_batch=forward_batch)
        return h + hidden_states


class LayerX(nn.Module):
    """A positional call into another argument order: self.self_attn(x, positions, forward_batch)."""

    def __init__(self):
        super().__init__()
        self.self_attn = AttnX()

    def forward(self, positions, hidden_states, forward_batch, residual=None):
        return self.self_attn(hidden_states, positions, forward_batch) + hidden_states
'''

HOOKS_SRC = '''
import torch


def kv_rows(layer, args, kwargs):
    fb = args[2] if len(args) > 2 else kwargs.get("forward_batch")
    a = layer.self_attn
    loc = fb.out_cache_loc.long()
    return {"attn": (a.pool, 0, loc), "index_k": (a.pages, 0, torch.unique(loc // 4))}
'''


@pytest.fixture()
def fake(monkeypatch, tmp_path):
    mod = types.ModuleType("_mk_fake_sgl_verify")
    exec(compile(FAKE_SRC, "_mk_fake_sgl_verify", "exec"), mod.__dict__)
    monkeypatch.setitem(sys.modules, "_mk_fake_sgl_verify", mod)
    task = tmp_path / "task"
    task.mkdir()
    (task / "layer_hooks.py").write_text(HOOKS_SRC)
    monkeypatch.setenv("MK_TASK_DIR", str(task))
    for k in [k for k in sys.modules if k == "_mk_tvb_layer_hooks"]:
        monkeypatch.delitem(sys.modules, k)
    return mod


class _Mode:
    def __init__(self, verify):
        self.verify = verify

    def is_target_verify(self):
        return self.verify

    def is_decode(self):
        return not self.verify


def _req_to_token(R):
    return torch.arange(R * 64).view(R, 64)


def verify_batch(prefix, Q):
    """fw_sglang_verify's step: seq_lens = P_r (prefix_excl_q), positions = P_r + arange(Q), out_cache_loc = the
    slots of P_r .. P_r+Q-1, row r*Q + j sees P_r + j + 1 keys (the backend's verify metadata)."""
    R = len(prefix)
    rt = _req_to_token(R)
    pos = torch.cat([p + torch.arange(Q) for p in prefix])
    loc = torch.cat([rt[r, p:p + Q] for r, p in enumerate(prefix)])
    return types.SimpleNamespace(forward_mode=_Mode(True), seq_lens=torch.tensor(prefix), positions=pos,
                                 out_cache_loc=loc, req_to_token=rt, row_req=[r for r in range(R) for _ in range(Q)],
                                 kv_lens=[p + j + 1 for p in prefix for j in range(Q)])


def decode_batch(prefix):
    R = len(prefix)
    rt = _req_to_token(R)
    return types.SimpleNamespace(forward_mode=_Mode(False), seq_lens=torch.tensor([p + 1 for p in prefix]),
                                 positions=torch.tensor(prefix), out_cache_loc=torch.stack(
                                     [rt[r, p] for r, p in enumerate(prefix)]), req_to_token=rt,
                                 row_req=list(range(R)), kv_lens=[p + 1 for p in prefix])


def _pool0(R):
    g = torch.Generator().manual_seed(7)
    return torch.randn(4 * 64, 16, generator=g)


def _hidden(T, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(T, 8, generator=g)


def _control_cls(P, CB, name, cls="Layer"):
    src = P.render_control(f"_mk_fake_sgl_verify:{cls}", name, "custom", CB.TV_BLOCK_BUGS[name], "",
                           bodies={"custom": CB.TV_BLOCK_CONTROL_BODIES[name]})
    ns = {}
    exec(compile(src, f"<control {name}>", "exec"), ns)
    return ns[f"Mk{cls}"]


def _run(layer, fb, x, pool):
    layer.self_attn.pool = pool.clone()
    layer.self_attn.pages.zero_()
    with torch.no_grad():
        return layer(fb.positions, x, fb)


# ---------------------------------------------------------------------------------------------------------------
# each body perturbs the verify step (and only it)
# ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("cls", ["Layer", "LayerX"])
def test_pos0_perturbs_verify_rows(P, CB, fake, cls):
    Mk = _control_cls(P, CB, "tv_block_pos0", cls)
    ctl, nat = Mk(), getattr(fake, cls)()
    R, Q, prefix = 2, 3, [5, 9]
    fb, x, pool = verify_batch(prefix, Q), _hidden(R * Q, 1), _pool0(R)
    out_c, out_n = _run(ctl, fb, x, pool), _run(nat, fb, x, pool)
    seen = ctl.self_attn.seen_positions[-1]
    assert torch.equal(seen, torch.tensor([5, 5, 5, 9, 9, 9]))
    assert torch.equal(fb.positions, torch.tensor([5, 6, 7, 9, 10, 11]))    # the batch's own tensor untouched
    rows = out_c.sub(out_n).abs().amax(-1)
    assert torch.equal(rows[0::Q], torch.zeros(R))                          # row 0 of a block: its own position
    assert bool((rows.view(R, Q)[:, 1:] > 1e-3).all())                      # every later row: wrong position
    assert "forward" not in vars(ctl.self_attn)                              # restored
    # a decode batch: untouched
    fd, xd = decode_batch([5, 9]), _hidden(2, 2)
    assert torch.equal(_run(ctl, fd, xd, pool), _run(nat, fd, xd, pool))


def test_skip_last_slot_perturbs_verify_kv(P, CB, fake):
    Mk = _control_cls(P, CB, "tv_block_skip_last_slot")
    ctl, nat = Mk(), fake.Layer()
    R, Q, prefix = 2, 3, [5, 9]
    fb, x, pool = verify_batch(prefix, Q), _hidden(R * Q, 1), _pool0(R)
    out_c, out_n = _run(ctl, fb, x, pool), _run(nat, fb, x, pool)
    assert torch.equal(out_c, out_n)            # this step reads its own fresh KV: only a later step can see it
    loc = fb.out_cache_loc
    last, rest = loc.view(R, Q)[:, Q - 1], loc.view(R, Q)[:, :Q - 1].reshape(-1)
    assert torch.equal(ctl.self_attn.pool[last], pool[last])                      # never written
    assert not torch.equal(nat.self_attn.pool[last], pool[last])
    assert torch.equal(ctl.self_attn.pool[rest], nat.self_attn.pool[rest])        # the other rows written
    assert torch.equal(ctl.self_attn.pages, nat.self_attn.pages)                  # page-level entry left alone
    assert "forward" not in vars(ctl.self_attn)
    fd, xd = decode_batch([5, 9]), _hidden(2, 2)
    _run(ctl, fd, xd, pool)
    _run(nat, fd, xd, pool)
    assert torch.equal(ctl.self_attn.pool, nat.self_attn.pool)                    # decode: untouched


def test_skip_last_slot_without_token_rows_cannot_run(P, CB, fake, tmp_path, monkeypatch):
    task = tmp_path / "task_pages_only"
    task.mkdir()
    (task / "layer_hooks.py").write_text(HOOKS_SRC.replace('{"attn": (a.pool, 0, loc), ', '{'))
    monkeypatch.setenv("MK_TASK_DIR", str(task))
    Mk = _control_cls(P, CB, "tv_block_skip_last_slot")
    with pytest.raises(RuntimeError, match="no token-row pool"):
        _run(Mk(), verify_batch([5, 9], 3), _hidden(6, 1), _pool0(2))


# ---------------------------------------------------------------------------------------------------------------
# caught by the judge's own checks; weak / off-phase / missing controls fail
# ---------------------------------------------------------------------------------------------------------------

EAGER = [(2, 3, [5, 9]), (3, 4, [7, 3, 11])]
SEQ = (2, 3, [5, 9], 3)          # R, Q, first prefixes, steps (accept-all: +Q a step)


def _eager_cases(fake, MT):
    cases = []
    for i, (R, Q, prefix) in enumerate(EAGER):
        fb, x, pool = verify_batch(prefix, Q), _hidden(R * Q, 10 + i), _pool0(R)
        ref = _run(fake.Layer(), fb, x, pool)
        cases.append({"args": (fb, x, pool), "ref": ref,
                      "sig": MT.sig_for("target_verify", R, Q, [p + Q for p in prefix])})
    fd, xd = decode_batch([5, 9]), _hidden(2, 20)
    cases.append({"args": (fd, xd, _pool0(2)), "ref": _run(fake.Layer(), fd, xd, _pool0(2)),
                  "sig": MT.sig_for("decode", 2, 1, [6, 10])})
    return cases


def _seq_cases(fake, MT):
    R, Q, prefix, n = SEQ
    steps = [([p + s * Q for p in prefix], _hidden(R * Q, 30 + s)) for s in range(n)]
    nat = fake.Layer()
    nat.self_attn.pool = _pool0(R)
    cases = []
    for pre, x in steps:
        fb = verify_batch(pre, Q)
        with torch.no_grad():
            ref = nat(fb.positions, x, fb)
        cases.append({"args": (fb, x), "ref": ref, "sig": MT.sig_for("target_verify", R, Q, [p + Q for p in pre])})
    return cases


def _report(H, fake, MT, layer_cls):
    def eager_call(args):
        fb, x, pool = args
        return _run(layer_cls(), fb, x, pool)

    seq_layer = layer_cls()
    seq_layer.self_attn.pool = _pool0(SEQ[0])

    def seq_call(args):
        fb, x = args
        with torch.no_grad():
            return seq_layer(fb.positions, x, fb)

    ok_e, eager = H.check_correct_multi(eager_call, _eager_cases(fake, MT), TOL)
    ok_s, seq = H.check_correct_sequence(seq_call, _seq_cases(fake, MT), TOL)
    return ok_e and ok_s, {"rank0": {"eager": eager, "sequence": seq}}


def _fam(F):
    return F.load_family(os.path.join(FAMS, "sglang_dsa_decoder.json"))


def _cat_problems(C, F, task_results, specs):
    return C.category_problems(_fam(F), {}, task_results, specs, {}, env=_env(F, ["decode", "target_verify"]))


@pytest.mark.parametrize("name", ["tv_block_pos0", "tv_block_skip_last_slot"])
def test_control_caught_on_verify_cases(P, CB, C, F, H, MT, fake, name):
    ok, rep = _report(H, fake, MT, _control_cls(P, CB, name))
    assert ok is False
    fails = {s: [c["case"] for c in rep["rank0"][s] if c["correct"] is not True] for s in ("eager", "sequence")}
    assert fails["sequence"] and all("tv_r2q3" in c for c in fails["sequence"])
    if name == "tv_block_pos0":
        assert fails["eager"] and all(c.startswith("tv_r") for c in fails["eager"])   # never the decode case
    else:
        assert fails["eager"] == []          # its declared check is sequence only
    # the native layer itself passes every check (the fake's reference is exact)
    ok_n, _ = _report(H, fake, MT, fake.Layer)
    assert ok_n is True
    spec = {"checks": CB.TV_BLOCK_CHECKS[name], "bug": CB.TV_BLOCK_BUGS[name], "category": "tv_block"}
    good, summary = C.eval_task_control(name, spec, ok, None, rep, False, required=True)
    assert good is True, summary["why"]
    assert summary["aimed_phase"] == "target_verify" and summary["failing_phases"] == ["target_verify"]
    assert summary["min_failing_err"] > 10 * TOL
    res = {name: dict(summary, verdict="ok")}
    assert _cat_problems(C, F, res, {name: spec}) == []
    # without the controls.json category the family control id / catalogue pattern still counts
    assert _cat_problems(C, F, res, {name: {"checks": spec["checks"]}}) == []


def test_weak_control_fails(P, CB, C, F, H, MT, fake):
    """A tv_block control that changes nothing (here: pos0 around a layer whose call carries no ``positions``
    parameter to bind) is NO_EFFECT -> FAIL, and the category stays unsatisfied (as today: weak control -> fail)."""
    src = FAKE_SRC + '''

class AttnNoPos(Attn):
    def forward(self, *args, **kwargs):
        return Attn.forward(self, *args, **kwargs)


class LayerNoPos(Layer):
    def __init__(self):
        super().__init__()
        self.self_attn = AttnNoPos()
'''
    exec(compile(src, "_mk_fake_sgl_verify", "exec"), fake.__dict__)
    Mk = _control_cls(P, CB, "tv_block_pos0", "LayerNoPos")
    ok, rep = _report(H, fake, MT, Mk)
    assert ok is True                       # the wrong adapter is not wrong: nothing to catch
    spec = {"checks": ["eager", "sequence"], "category": "tv_block"}
    good, summary = C.eval_task_control("tv_block_pos0", spec, ok, None, rep, False, required=True)
    assert good is False and "changed nothing" in summary["why"]
    probs = _cat_problems(C, F, {"tv_block_pos0": dict(summary, verdict="FAIL")}, {"tv_block_pos0": spec})
    assert probs == ["category tv_block: no caught control (tried ['tv_block_pos0', 'tv_block_skip_last_slot']): a "
                     "required category must have a negative control the unittest catches"]


def test_missing_control_fails(C, F):
    probs = _cat_problems(C, F, {}, {})
    assert probs == ["category tv_block: no caught control (tried ['tv_block_pos0', 'tv_block_skip_last_slot']): a "
                     "required category must have a negative control the unittest catches"]
    # decode-only SGLang task: not required (no diff for the decode rows)
    assert C.category_problems(_fam(F), {}, {}, {}, {}, env=_env(F, ["decode"])) == []


def _synthetic(sig_fail, sig_pass):
    return {"rank0": {"eager": [{"case": sig_fail, "correct": False, "max_rel_err": 0.9},
                                {"case": sig_pass, "correct": True, "max_rel_err": 0.0}],
                      "sequence": [{"case": f"seq[0]:{sig_fail}", "correct": False, "max_rel_err": 0.7}]}}


def test_caught_only_off_verify_does_not_count(C, F):
    """A control of category tv_block caught only on decode cases passes as a control but does not satisfy the
    category (aimed at target_verify): stricter than the plain J-F5 rule, fail closed."""
    rep = _synthetic("w2_ctx64", "tv_r2q3_ctx64")
    spec = {"checks": ["eager", "sequence"], "category": "tv_block"}
    good, summary = C.eval_task_control("hand_tv_ctl", spec, False, None, rep, False)
    assert good is True and summary["failing_phases"] == ["decode"]
    probs = _cat_problems(C, F, {"hand_tv_ctl": dict(summary, verdict="ok")}, {"hand_tv_ctl": spec})
    assert probs and "no control caught on a target_verify case" in probs[0]
    # the same control caught on a verify case counts
    rep2 = _synthetic("tv_r2q3_ctx64", "w2_ctx64")
    good2, s2 = C.eval_task_control("hand_tv_ctl", spec, False, None, rep2, False)
    assert good2 and _cat_problems(C, F, {"hand_tv_ctl": dict(s2, verdict="ok")}, {"hand_tv_ctl": spec}) == []
    # a verify case failing without a finite error (an exception, not KV-write evidence) shows no bug ran
    rep3 = {"rank0": {"eager": [{"case": "tv_r2q3_ctx64", "correct": False, "max_rel_err": None},
                                {"case": "w2_ctx64", "correct": False, "max_rel_err": 0.5}],
                      "sequence": [{"case": "seq[0]:w2_ctx64", "correct": False, "max_rel_err": 0.5}]}}
    _, s3 = C.eval_task_control("hand_tv_ctl", spec, False, None, rep3, False)
    assert s3["failing_phases"] == ["decode"]
    # an older summary without failing_phases (judged before this rule) never counts
    assert _cat_problems(C, F, {"hand_tv_ctl": {"verdict": "ok"}}, {"hand_tv_ctl": spec})


def test_other_controls_summary_unchanged(C):
    """Only a PHASE_AIMED control's summary carries aimed_phase / failing_phases: every other record is as before."""
    rep = _synthetic("tv_r2q3_ctx64", "w2_ctx64")
    for name, spec in (("corrupt_topk_out", {"checks": ["eager", "sequence"], "category": "topk_out"}),
                       ("tv_skip_last_kv_slot", {"checks": ["sequence"]}), ("hand", {"checks": ["eager"]})):
        _, s = C.eval_task_control(name, spec, False, None, rep, False, required=True)
        assert "aimed_phase" not in s and "failing_phases" not in s


def test_materialise_by_hand_passes_static_s15(P, CB, C, tmp_path):
    """The recipe the orchestrator uses until tools/plan_controls.py generates them: render each body with
    render_control around candidate_bind.target, controls.json {checks, bug, category}; static S15
    (check_task_controls) accepts it, task_controls lists it, and the tool maps the names to tv_block."""
    task = tmp_path / "task"
    meta = {"candidate_bind": {"kind": "rebind", "target": "m.x:L", "impl_module": "mk_adapter"}}
    specs = {}
    for name, body in CB.TV_BLOCK_CONTROL_BODIES.items():
        d = task / "controls" / name
        d.mkdir(parents=True)
        (d / "mk_adapter.py").write_text(P.render_control("m.x:L", name, "custom", CB.TV_BLOCK_BUGS[name], "",
                                                          bodies={"custom": body}))
        specs[name] = {"checks": CB.TV_BLOCK_CHECKS[name], "bug": CB.TV_BLOCK_BUGS[name], "category": "tv_block"}
        assert P.category_of(name) == "tv_block"
    (task / "controls" / "controls.json").write_text(json.dumps(specs))
    rep = types.SimpleNamespace(errors=[], info={})
    rep.err = rep.errors.append
    C.check_task_controls(str(task), meta, rep, graph=True)
    assert rep.errors == []
    assert sorted(n for n, _, _ in C.task_controls(str(task), meta)) == sorted(CB.TV_BLOCK_CONTROL_BODIES)


# ---------------------------------------------------------------------------------------------------------------
# the generator (tools/plan_controls.py) plans them for exactly the SGLang target_verify tasks of the 4 families
# ---------------------------------------------------------------------------------------------------------------

def _fw(P, monkeypatch, name="sglang"):
    monkeypatch.delenv("MK_CONTROLS_FW_DIR", raising=False)
    P._FW_CACHE.clear()
    return P.framework_controls(name)


@pytest.mark.parametrize("fid", VERIFY_FAMILIES)
def test_generator_plans_tv_block_for_sglang_verify(P, CB, fid, monkeypatch):
    assert sorted(P.tv_block_families()) == sorted(VERIFY_FAMILIES)
    fw = _fw(P, monkeypatch)
    for meta in ({"phases": ["decode", "target_verify"], "family": {"id": fid}, "framework": {"name": "sglang"}},
                 {"mt": {"phases": ["target_verify"]}, "family": {"id": fid}, "framework": {"name": "sglang"}}):
        plan, bodies = P.tv_block_plan(fw, meta)
        assert sorted(plan) == ["tv_block_pos0", "tv_block_skip_last_slot"]
        for n, c in plan.items():
            assert c == {"kind": n, "bug": CB.TV_BLOCK_BUGS[n], "checks": CB.TV_BLOCK_CHECKS[n]}
            assert bodies[n] == CB.TV_BLOCK_CONTROL_BODIES[n]
    # family not recorded yet: planned (fail closed)
    assert P.tv_block_plan(fw, {"phases": ["target_verify"]})[0]


@pytest.mark.parametrize("fw,meta", [
    ("sglang", {"phases": ["decode"], "family": {"id": "sglang_dsa_decoder"}}),
    ("sglang", {}),
    ("sglang", {"phases": ["decode"]}),
    ("vllm", {"phases": ["decode", "target_verify"], "family": {"id": "decoder_residual_1pool"},
              "framework": {"name": "vllm"}}),
    ("vllm", {"phases": ["decode", "target_verify"], "family": {"id": "decoder_attn_indexer_2pool"},
              "framework": {"name": "vllm"}}),
    ("vllm", {"phases": ["decode", "target_verify"]}),
    ("sglang", {"phases": ["draft_extend", "draft_decode"], "family": {"id": "sglang_dsa_draft"}}),
    ("sglang", {"phases": ["target_verify"], "family": {"id": "linear_state_decoder"}}),
])
def test_generator_plans_nothing_elsewhere(P, fw, meta, monkeypatch):
    assert P.tv_block_plan(_fw(P, monkeypatch, fw), meta) == ({}, {})


def _gen(P, tmp_path, meta, name):
    task = tmp_path / name
    task.mkdir()
    (task / "meta.json").write_text(json.dumps(meta))
    loaded = {"params": {"self_attn.o_proj.weight": [[8, 8], "bfloat16"],
                         "input_layernorm.weight": [[8], "bfloat16"]}}
    written, kept, _ = P.generate(str(task), framework="sglang", target="_mk_fake_sgl_verify:Layer", tp=1,
                                  graph=True, kv_cache_dtype="auto", loaded=loaded, ref={}, meta=meta)
    return task, written


def test_generator_writes_rendered_controls(P, CB, C, F, H, MT, fake, tmp_path, monkeypatch):
    """generate() on an SGLang target_verify task writes both controls (controls.json {checks, bug, category
    tv_block}); the rendered files are exactly what the bodies render, are caught by the harness checks on verify
    cases and satisfy the family category; a decode-only task gets byte-identical output to the same call without
    target_verify (nothing added)."""
    meta = {"phases": ["decode", "target_verify"], "family": {"id": "sglang_dsa_decoder"}, "tp": 1,
            "candidate_bind": {"kind": "rebind", "target": "_mk_fake_sgl_verify:Layer", "impl_module": "mk_adapter"}}
    task, written = _gen(P, tmp_path, meta, "tv")
    assert {"tv_block_pos0", "tv_block_skip_last_slot"} <= set(written)
    specs = json.loads((task / "controls" / "controls.json").read_text())
    res = {}
    for n in ("tv_block_pos0", "tv_block_skip_last_slot"):
        assert specs[n] == {"checks": CB.TV_BLOCK_CHECKS[n], "bug": CB.TV_BLOCK_BUGS[n], "category": "tv_block"}
        src = (task / "controls" / n / "mk_adapter.py").read_text()
        assert src == P.render_control("_mk_fake_sgl_verify:Layer", n, n, CB.TV_BLOCK_BUGS[n], "",
                                       bodies={n: CB.TV_BLOCK_CONTROL_BODIES[n]})
        ns = {}
        exec(compile(src, n, "exec"), ns)
        ok, rep = _report(H, fake, MT, ns["MkLayer"])
        good, summary = C.eval_task_control(n, specs[n], ok, None, rep, False, required=True)
        assert good, summary["why"]
        res[n] = dict(summary, verdict="ok")
    assert _cat_problems(C, F, res, specs) == []
    rep = types.SimpleNamespace(errors=[], info={})
    rep.err = rep.errors.append
    C.check_task_controls(str(task), meta, rep, graph=True)
    assert rep.errors == []
    # decode-only: no tv_block written, and the rest is identical to the verify task's output
    dtask, dwritten = _gen(P, tmp_path, dict(meta, phases=["decode"]), "dec")
    assert not [n for n in dwritten if n.startswith("tv_block")]
    assert sorted(dwritten) == sorted(n for n in written if not n.startswith("tv_block"))
    dspecs = json.loads((dtask / "controls" / "controls.json").read_text())
    assert dspecs == {k: v for k, v in specs.items() if not k.startswith("tv_block")}
    for n in dwritten:
        assert (dtask / "controls" / n / "mk_adapter.py").read_text() == \
            (task / "controls" / n / "mk_adapter.py").read_text()


def test_generator_refuses_example_without_tv_block(P, tmp_path, monkeypatch):
    """An adapted control-bodies copy without the tv_block names: SystemExit, never a missing required control."""
    src = open(EX).read().split("# MKDRAFT3-tv")[0]
    d = tmp_path / "fw"
    d.mkdir()
    (d / "control_bodies_sglang_copy.py").write_text(src)
    monkeypatch.setenv("MK_CONTROLS_FW_DIR", str(d))
    P._FW_CACHE.clear()
    try:
        fw = P.framework_controls("sglang")
        with pytest.raises(SystemExit, match="tv_block"):
            P.tv_block_plan(fw, {"phases": ["target_verify"], "family": {"id": "sglang_dsa_decoder"}})
        assert P.tv_block_plan(fw, {"phases": ["decode"], "family": {"id": "sglang_dsa_decoder"}}) == ({}, {})
    finally:
        P._FW_CACHE.clear()
