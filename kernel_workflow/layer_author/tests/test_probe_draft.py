"""MKDRAFT3-G2: the probe on DRAFTER phases (draft_extend / draft_decode), CPU, fake drafter layers.

The probe's rank side (``rank_main`` with a fake rank / probe sink, ``jp6_rank_main``) runs the drafter sequences of the
KUT method code ``examples/probe_sequences/probe_seq_draft.py`` (planned on the KUT case model) on a fake drafter
"layer" (entry + attention over a per-request KV pool through a top-k seed), native sub-steps through ``call_native``,
the seed / hidden hand-over through ``draft_seed`` / ``draft_carry`` / ``draft_bind``; the judge (``probe.judge``)
then decides on the records. A correct candidate passes; a candidate that ignores the seed (its own top-k), reads a
stale seed (the previous cycle's), reads row 0 for every request, or runs the native path silently FAILS (never a
pass, never blocked); hooks / facts / sequences the probe cannot run as the framework would are BLOCKED.
Fails on f908c1b5 (the probe blocked every drafter phase: DRAFT_PHASE_BLOCK)."""
import importlib.util
import json
import os
import types

import pytest

import direct_fakes as F

torch = pytest.importorskip("torch")

LA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KUT_LAYER = os.path.join(os.path.dirname(os.path.dirname(LA)), "e2e_workflow", "knowledge",
                         "kernel_extraction_skills", "kernel-ut", "layer")
PSD_PATH = os.path.join(KUT_LAYER, "examples", "probe_sequences", "probe_seq_draft.py")
DF_PATH = os.path.join(KUT_LAYER, "tests", "draft_fixture.py")
FAMILY_PATH = os.path.join(KUT_LAYER, "families", "sglang_dsa_draft.json")
H = 4
W = 2048                        # meta.mt.draft.seed.width of the fixture (GLM-5.3 NextN, design 11.5)
PAD = -1
NPOS = 8400


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def PSD():
    return _load("_g2_probe_seq_draft", PSD_PATH)


@pytest.fixture(scope="module")
def DF():
    return _load("_g2_draft_fixture", DF_PATH)


@pytest.fixture
def mods():
    with F.judge_modules() as m:
        yield m


# ---------------------------------------------------------------------------
# the fake drafter layer
# ---------------------------------------------------------------------------

def window_topk(pos):
    """The layer's own top-k of a row at ``pos`` (content-free stand-in for the indexer): the W latest positions
    <= pos, valid first, then the pad."""
    idx = torch.arange(int(pos) - W + 1, int(pos) + 1, dtype=torch.int32)
    idx = idx[idx >= 0]
    return torch.cat([idx, torch.full((W - idx.numel(),), PAD, dtype=torch.int32)])


def seed_term(s):
    """The part of the attention output that depends on the seed beyond the keys it gathers (count of valid entries,
    their mean): a stage reference reads it from the seed_topk port."""
    s = s.to(torch.float64)
    valid = (s >= 0).to(torch.float64)
    return (valid.sum(-1) / W + (s.clamp(min=0) * valid).sum(-1) / valid.sum(-1).clamp(min=1) * 1e-3)[:, None]


class KV:
    """One draft KV pool per sequence: [R, NPOS, H] float32 (rows of request r at its positions), pre-filled
    deterministically below the prefix (the captured pages)."""

    def __init__(self, R):
        p = torch.arange(NPOS, dtype=torch.float32)[None, :, None]
        r = torch.arange(R, dtype=torch.float32)[:, None, None]
        h = torch.arange(H, dtype=torch.float32)[None, None, :]
        self.cache = torch.sin(0.013 * p + 0.7 * r + 0.3 * h).contiguous()
        self.slots = torch.tensor([0])
        self.seq_lens = torch.tensor([0])


def _gather(kv, req, seed_row):
    ok = seed_row >= 0
    rows = kv.cache[req, seed_row[ok].long()]
    return rows.mean(0) if rows.shape[0] else torch.zeros(H)


class Sink:
    """mk_runtime.probe stand-in: put() during a call, take() after it."""

    def __init__(self):
        self.ports, self.info, self.on = {}, {}, False

    def begin(self):
        self.ports, self.info, self.on = {}, {}, True

    def put(self, sid, name, t):
        if self.on:
            self.ports.setdefault(sid, {})[name] = t.detach().clone()

    def note(self, **kw):
        if self.on:
            self.info.update(kw)

    def take(self):
        self.on = False
        return {"ports": self.ports, "info": self.info, "error": 0, "sites": {}}


def layer(args, sink=None, variant="good", state=None):
    """The drafter layer on ``args`` = (a, kw, kv): a = [e, h, positions, seed]; returns (y, residual, seed_out).
    ``sink``: the candidate's probe build (ports + blocks); ``variant`` a candidate defect."""
    a, kw, kv = args
    e, h, pos, seed = a
    x = (e + h).float()
    req = kw["row_req"]
    ext = kw["phase"] == "draft_extend"
    for t in range(x.shape[0]):
        kv.cache[req[t], int(pos[t])] = x[t]
    own = torch.stack([window_topk(int(p)) for p in pos])
    if ext:
        used = own
    else:
        used = seed
        if variant in ("own_seed", "own_seed_hidden"):
            used = own
        elif variant == "row0":
            used = seed[:1].expand_as(seed).clone()
        elif variant == "stale":
            used = state.setdefault(id(kv), seed.clone())
    ctx = torch.stack([_gather(kv, req[t], used[t]) for t in range(x.shape[0])])
    y = (x.double() + ctx.double() + seed_term(used)).float()
    if sink is not None:
        port_seed = seed if variant == "own_seed_hidden" else used
        sink.put("attn", "x", x)
        if ext:
            # the indexer / top-k stage runs on draft_extend only; the attention reads its seed_out there
            sink.put("seed", "pos", pos.clone())
            sink.put("seed", "seed_out", own)
            sink.put("attn", "seed_out", own)
            if variant == "export_foreign":
                sink.put("attn", "seed_topk", own)          # a decode-only port exported on the extend
        else:
            sink.put("attn", "seed_topk", port_seed)
            if variant in ("export_foreign", "undeclared"):
                sink.put("seed", "pos", pos.clone())          # the extend-only stage computed on a decode step
                sink.put("seed", "seed_out", own)
        sink.put("attn", "ctx", ctx)
        sink.put("attn", "y", y)
        sink.note(blocks="all")
    seed_ret = own
    if ext and variant == "bad_seed_return":
        seed_ret = torch.roll(own, 1, dims=0)       # hands over another row's top-k than its seed_out port says
    return y, h.float(), seed_ret if ext else None


REFS = f'''import torch
W = {W}
def seed_term(s):
    s = s.to(torch.float64)
    valid = (s >= 0).to(torch.float64)
    return (valid.sum(-1) / W + (s.clamp(min=0) * valid).sum(-1) / valid.sum(-1).clamp(min=1) * 1e-3)[:, None]
def topk(pos):
    out = []
    for p in pos.tolist():
        idx = torch.arange(int(p) - W + 1, int(p) + 1, dtype=torch.int32)
        idx = idx[idx >= 0]
        out.append(torch.cat([idx, torch.full((W - idx.numel(),), -1, dtype=torch.int32)]))
    return torch.stack(out).double()
def sel(X):
    return X["seed_topk"] if "seed_topk" in X else X["seed_out"]
STAGE_IO = {{
    "seed": {{"ref": lambda S, key, X, r: (topk(X[r]["pos"]),)}},
    "attn": {{"ref": lambda S, key, X, r: (X[r]["x"].double() + X[r]["ctx"].double() + seed_term(sel(X[r])),)}},
}}
'''
def attn_stage(phases):
    """The attention stage of a drafter Contract for the task's ``phases``: the seed it reads is the decode's
    handed-over ``seed_topk`` or, on the extend, the top-k stage's ``seed_out``; each declared for its phase when the
    task has both (MKDRAFT3-G2 port phases)."""
    ins = [{"name": "x", "dtype": "fp32", "shape": "[w,4]"}]
    both = len(phases) == 2
    if "draft_decode" in phases:
        ins.append(dict({"name": "seed_topk", "dtype": "int32", "shape": f"[w,{W}]"},
                        **({"phases": ["draft_decode"]} if both else {})))
    if "draft_extend" in phases:
        ins.append(dict({"name": "seed_out", "dtype": "int32", "shape": f"[w,{W}]"},
                        **({"phases": ["draft_extend"]} if both else {})))
    ins.append({"name": "ctx", "dtype": "fp32", "shape": "[w,4]"})
    return {"id": "attn", "inputs": ins, "outputs": [{"name": "y", "dtype": "fp32", "shape": "[w,4]"}],
            "numerics": {"y": {"tol": 1e-5}}}


def seed_stage(phases):
    return dict({"id": "seed", "inputs": [{"name": "pos", "dtype": "int64", "shape": "[w]"}],
                 "outputs": [{"name": "seed_out", "dtype": "int32", "shape": f"[w,{W}]"}],
                 "numerics": {"seed_out": {"tol": 0.0}}},
                **({"phases": ["draft_extend"]} if len(phases) == 2 else {}))


def stages_of(phases):
    return ([seed_stage(phases)] if "draft_extend" in phases else []) + [attn_stage(phases)]


FAMILY = {"state": {"deferred_state": {"inputs": {"seed_topk": ["T", "seed_width"]}, "optional": True}},
          "probe_hints": [{"name": "seed", "carries": ["deferred_state.seed_topk"]}]}


class Env:
    """The drafter harness stand-in for probe_seq_draft.build (ENV_CALLS)."""

    def __init__(self, meta, steps):
        self.meta, self.steps, self.seq_lens_semantics = meta, steps, "prefix_plus_q"

    def draft_kv(self, prefix, spare):
        return KV(len(prefix))

    def draft_args(self, sub, kv):
        pos = torch.tensor(sub["positions"], dtype=torch.int64)
        T = len(sub["positions"])
        g = torch.arange(T * H, dtype=torch.float32).reshape(T, H)
        e = torch.cos(0.1 * g + 0.01 * pos[:, None].float())
        h = torch.sin(0.2 * g + 0.02 * pos[:, None].float())
        seed = torch.zeros(T, W, dtype=torch.int32) if sub["phase"] == "draft_decode" else None
        return [e, h, pos, seed], {"seq_lens": list(sub["seq_lens"]), "phase": sub["phase"],
                                   "row_req": list(sub["row_req"]), "kv": kv}

    def positions_of(self, a, kw):
        return a[2].tolist()

    def seq_lens_of(self, a, kw):
        return kw["seq_lens"]

    def kv_of(self, a, kw):
        return kw["kv"]


def hooks(PSD, meta, variant="good", native="good", drop=()):
    """The task's layer_hooks for the fake drafter: candidate ``call`` (``variant``), ``call_native``, the hand-over."""
    state = {}
    ns = types.SimpleNamespace()
    ns.sink = Sink()

    def probe_sequences(env, kind, phase, steps):
        return PSD.probe_sequences_for(None, Env(meta, steps), kind, phase, steps)

    def call(args):
        if variant == "native_silent":
            return layer(args)                          # the native path: no ports, no blocks noted
        return layer(args, ns.sink, variant, state)

    def call_native(args):
        if native == "runs_candidate":
            return layer(args, ns.sink, "good", state)  # the 'native' call reaches the kernel: it exports ports
        return layer(args)

    def draft_seed(step, out):
        return out[2]

    def draft_carry(step, out):
        return {"hidden_prev": out[0] * 0.5, "input_embeds": out[0] * 0.25}

    def draft_bind(step, carry):
        a = step["args"][0]
        a[0], a[1] = carry["input_embeds"], carry["hidden_prev"]
        a[3] = carry.get("seed_topk")

    for k, v in dict(probe_sequences=probe_sequences, call=call, call_native=call_native, draft_seed=draft_seed,
                     draft_carry=draft_carry, draft_bind=draft_bind).items():
        if k not in drop:
            setattr(ns, k, v)
    return ns


def facts(DF, meta, **seed):
    f = DF.facts(meta)
    f["seed"].update(seed)
    return f


@pytest.fixture
def task_of(mods, tmp_path, DF):
    def make(phases, **seed):
        sub = tmp_path / "_".join(phases)
        os.makedirs(sub)
        t = F.make_task(str(sub), phases=phases)
        MT = DF.load_mt("_g2_mt")
        meta = DF.meta(MT, phases=list(phases))
        F.write(os.path.join(t, "facts", "draft.json"), json.dumps(facts(DF, meta, **seed)))
        # MKDRAFT3-LFIX B1: a drafter task (meta.mt mk.mt/2) with its frozen family (phase declarations are decided
        # against the family outputs / inputs / kv_pools)
        tm = json.load(open(os.path.join(t, "meta.json")))
        tm["mt"] = meta["mt"]
        F.write(os.path.join(t, "meta.json"), json.dumps(tm))
        F.write(os.path.join(t, "run", "family.json"), open(FAMILY_PATH).read())
        c = os.path.join(str(sub), "contract")
        F.write(os.path.join(c, "stages.json"), json.dumps({"stages": stages_of(phases)}))
        # the frozen iface: the seed is a deferred input only of a task with draft_decode (an extend-only drafter
        # computes its own top-k; J-P3 optional deferred state, MKE2E-4)
        dfr = {"inputs": {"seed_topk": [4, W]}} if "draft_decode" in phases else None
        F.write(os.path.join(t, "run", "layer_iface.json"), json.dumps({"state": {"deferred": dfr}}))
        F.write(os.path.join(c, "ref_stages.py"), REFS)
        return t, c, meta
    return make


class Ctl:
    def agree(self, ok):
        return bool(ok)


def rank_records(pb, task, meta, hk, phases, tmp_path, repeats=1, monkeypatch=None):
    """``rank_main`` on CPU: a fake rank (the hooks, the meta) and the hooks' sink as the kernel's mk_runtime.probe."""
    rk = types.SimpleNamespace(cases=hk, h=None, meta=meta, rank=0, world=1, task=task, ctl=Ctl(), close=lambda: None)
    mp = types.SimpleNamespace(_die_with_parent=lambda: None, _cap_file_size=lambda: None, _Rank=lambda t: rk)
    monkeypatch.setattr(pb, "_load_mp", lambda t: mp)
    monkeypatch.setattr(pb, "_probe_mod", lambda t: hk.sink)
    out = str(tmp_path / f"rank0_{len(os.listdir(str(tmp_path)))}.out")
    assert pb.rank_main(task, out, 4, repeats, 2, None, tuple(phases)) == 0
    res = torch.load(out, map_location="cpu", weights_only=False)
    return res


def jp6_of(pb, task, meta, hk, phases, tmp_path, monkeypatch):
    rk = types.SimpleNamespace(cases=hk, h=None, meta=meta, rank=0, world=1, task=task, ctl=Ctl(), close=lambda: None)
    mp = types.SimpleNamespace(_die_with_parent=lambda: None, _Rank=lambda t: rk)
    monkeypatch.setattr(pb, "_load_mp", lambda t: mp)
    d = tmp_path / f"jp6_{len(os.listdir(str(tmp_path)))}"
    os.makedirs(d)
    out = str(d / "rank0.out")
    assert pb.jp6_rank_main(task, out, tuple(phases), 4) == 0
    json.dump({"phases": list(phases), "jp6": {"0": {"records": out, "exit": 0}}}, open(d / "index.json", "w"))
    return pb.load_jp6(str(d))


def verdict(pb, task, c, meta, hk, phases, tmp_path, monkeypatch, repeats=1):
    res = rank_records(pb, task, meta, hk, phases, tmp_path, repeats, monkeypatch)
    recs = {"tp": 1, "configs": [{"blocks": "all", "ranks": {0: res}}]}
    jp6, jblocked = jp6_of(pb, task, meta, hooks_native_only(hk), phases, tmp_path, monkeypatch)
    blocked = dict(jblocked, **(res.get("blocked") or {}))
    return pb.judge(task, recs, c, None, family=FAMILY, steps=4, phases=tuple(phases), jp6=jp6,
                    blocked=blocked or None), res


def hooks_native_only(hk):
    """The J-P6 leg runs on the NATIVE overlay: its ``call`` is the native layer."""
    ns = types.SimpleNamespace(**vars(hk))
    ns.call = getattr(hk, "call_native", None) or hk.call
    return ns


# ---------------------------------------------------------------------------
# a correct candidate passes; the hand-over is the framework's
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("phases", [("draft_decode",), ("draft_extend",), ("draft_extend", "draft_decode")])
def test_correct_candidate_passes(mods, task_of, PSD, tmp_path, monkeypatch, phases):
    _, pb = mods
    task, c, meta = task_of(phases)
    r, res = verdict(pb, task, c, meta, hooks(PSD, meta), phases, tmp_path, monkeypatch, repeats=2)
    assert r["ok"], r["problems"]
    assert not r.get("blocked") and r["j_draft"] == [] and r["j_p6"] == []
    want = {n for p in phases for n in pb.DRAFT_PHASE_SEQS[p]}
    assert set(r["sequences"]) == want
    runs = {(c_["draft"]["phase"]) for c_ in res["calls"]}
    assert runs == set(phases)                             # only the declared phases ran on the candidate
    nat = {n["phase"] for n in res["draft_native"]}
    assert nat == ({"draft_extend", "draft_decode"} - set(phases)) | ({"draft_extend"} if "draft_decode" in phases
                                                                         else set())
    assert all(not n["ports"] and not n["exception"] for n in res["draft_native"])
    assert r["fresh_dependence"][phases[0]]["changed"] and r["fresh_dependence"][phases[0]]["written"] > 0


def test_seed_rows_are_the_last_accepted_rows_of_this_cycle(mods, task_of, PSD, tmp_path, monkeypatch):
    # the seed request r reads = the extend's top-k at row r * Q + a_r - 1 of ITS cycle (facts row_map
    # last_accepted_row; design 11.4), the facts' width / pad, as the framework hands it over; every chain step reuses it
    _, pb = mods
    task, c, meta = task_of(("draft_decode",))
    res = rank_records(pb, task, meta, hooks(PSD, meta), ("draft_decode",), tmp_path, 1, monkeypatch)
    seen = 0
    for call in res["calls"]:
        d = call["draft"]
        if d["phase"] != "draft_decode":
            continue
        ext = next(n for n in res["draft_native"] if n["seq"] == call["seq"] and n["step"] == d["seed_from"])
        assert ext["phase"] == "draft_extend" and ext["cycle"] == d["cycle"]
        Q = 6
        acc = d["accept_counts"]
        assert d["select"] == list(range(len(acc)))          # the decode step's own rows
        seq = PSD.plan(meta, PSD.seq_name(pb.seq_kind(call["seq"]), "draft_decode"), "draft_decode", 4)
        epos = seq[d["seed_from"]]["positions"]
        want = torch.stack([window_topk(epos[r * Q + a - 1]) for r, a in enumerate(acc)])
        assert torch.equal(call["seed_in"], want) and call["seed_in"].dtype == torch.int32
        assert int((call["seed_in"] == PAD).sum()) > 0       # a context below the width: pad rows handed over as is
        seen += 1
    assert seen == 4 + 2 * 4 + 2 * 4              # dd_after_de, dd_cycle_cached, dd_cycle_fresh


# ---------------------------------------------------------------------------
# candidates that must FAIL (not pass, not blocked)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variant,cat,word", [
    ("own_seed", "state_write", "port attn.seed_topk is not the seed"),          # recomputes its own top-k
    ("own_seed_hidden", "stage_numerics", "stage attn output y"),                 # exports the seed, ignores it
    ("stale", "state_write", "previous cycle's seed"),                            # the previous cycle's seed
    ("row0", "state_write", "row 0 for every request"),                           # row 0 for every request
    ("native_silent", "probe_ports", "did not export"),                           # the native path, silently
])
def test_wrong_candidates_fail(mods, task_of, PSD, tmp_path, monkeypatch, variant, cat, word):
    _, pb = mods
    task, c, meta = task_of(("draft_decode",))
    r, _ = verdict(pb, task, c, meta, hooks(PSD, meta, variant), ("draft_decode",), tmp_path, monkeypatch)
    assert not r["ok"] and not r.get("blocked") and r["category"] == cat, (r["category"], r["problems"][:3])
    assert any(word in p for p in r["problems"]), r["problems"][:4]


def test_silently_native_candidate_noting_blocks_still_fails(mods, task_of, PSD, tmp_path, monkeypatch):
    # the native path that even notes the block count: no stage port -> probe_ports, as for a target phase
    # (test_probe.py::test_missing_port_is_probe_ports); the probe cannot tell a kernel that computes natively AND
    # exports correct stage ports from a real one (neither for target phases): hollow / census legs of the gate
    _, pb = mods
    task, c, meta = task_of(("draft_decode",))
    hk = hooks(PSD, meta)
    hk.call = lambda args: (hk.sink.note(blocks="all"), layer(args))[1]
    r, _ = verdict(pb, task, c, meta, hk, ("draft_decode",), tmp_path, monkeypatch)
    assert not r["ok"] and not r.get("blocked") and r["category"] == "probe_ports"


def test_native_call_that_runs_the_candidate_fails(mods, task_of, PSD, tmp_path, monkeypatch):
    _, pb = mods
    task, c, meta = task_of(("draft_decode",))
    hk = hooks(PSD, meta, native="runs_candidate")
    res = rank_records(pb, task, meta, hk, ("draft_decode",), tmp_path, 1, monkeypatch)
    recs = {"tp": 1, "configs": [{"blocks": "all", "ranks": {0: res}}]}
    r = pb.judge(task, recs, c, None, family=FAMILY, steps=4, phases=("draft_decode",),
                 jp6={"draft_decode": {"written": 8, "changed": True, "err": 1.0}})
    assert not r["ok"] and r["category"] == "census" and any("call_native ran the candidate" in p for p in r["problems"])


def test_extend_whose_handed_over_seed_is_not_its_port_fails(mods, task_of, PSD, tmp_path, monkeypatch):
    _, pb = mods
    task, c, meta = task_of(("draft_extend",))
    r, _ = verdict(pb, task, c, meta, hooks(PSD, meta, "bad_seed_return"), ("draft_extend",), tmp_path, monkeypatch)
    assert not r["ok"] and not r.get("blocked") and r["category"] == "state_write"
    assert any("is not the index set of its port seed.seed_out" in p for p in r["problems"])


def test_seed_port_absent_fails(mods, task_of, PSD, tmp_path, monkeypatch):
    _, pb = mods
    task, c, meta = task_of(("draft_decode",))
    res = rank_records(pb, task, meta, hooks(PSD, meta), ("draft_decode",), tmp_path, 1, monkeypatch)
    for call in res["calls"]:
        call["ports"]["attn"].pop("seed_topk")
    recs = {"tp": 1, "configs": [{"blocks": "all", "ranks": {0: res}}]}
    r = pb.judge(task, recs, c, None, family=FAMILY, steps=4, phases=("draft_decode",),
                 jp6={"draft_decode": {"written": 8, "changed": True, "err": 1.0}})
    assert not r["ok"] and any("no stage input port carries the seed" in p for p in r["j_draft"])


def test_handover_failure_fails(mods, task_of, PSD, tmp_path, monkeypatch):
    # a candidate extend whose outputs give no seed in the facts' form (here: wrong width) cannot be handed over
    _, pb = mods
    task, c, meta = task_of(("draft_extend", "draft_decode"))
    hk = hooks(PSD, meta)
    hk.draft_seed = lambda step, out: out[2][:, :W - 1]
    r, res = verdict(pb, task, c, meta, hk, ("draft_extend", "draft_decode"), tmp_path, monkeypatch)
    assert not r["ok"] and not r.get("blocked")
    assert any("hand-over" in p and "facts.draft.seed.width" in p for p in r["problems"])


# ---------------------------------------------------------------------------
# blocked (never a pass): what the probe cannot run as the framework would
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("drop", ["call_native", "draft_seed", "draft_carry", "draft_bind"])
def test_hook_without_a_drafter_call_is_blocked(mods, task_of, PSD, tmp_path, monkeypatch, drop):
    _, pb = mods
    task, c, meta = task_of(("draft_decode",))
    r, res = verdict(pb, task, c, meta, hooks(PSD, meta, drop=(drop,)), ("draft_decode",), tmp_path, monkeypatch)
    assert r["blocked"] and not r["ok"] and drop in r["problems"][0] and not res["calls"]


@pytest.mark.parametrize("seed,word", [({"row_map": "first_row"}, "row_map"), ({"chain_reuse": "first_step"},
                                                                                   "chain_reuse"),
                                       ({"width": 1024}, "width"), ({"pad": None}, "pad")])
def test_facts_the_probe_does_not_hand_over_block(mods, task_of, PSD, tmp_path, monkeypatch, seed, word):
    _, pb = mods
    task, c, meta = task_of(("draft_decode",), **seed)
    r, _ = verdict(pb, task, c, meta, hooks(PSD, meta), ("draft_decode",), tmp_path, monkeypatch)
    assert r["blocked"] and not r["ok"] and word in r["problems"][0]


def test_no_facts_blocks(mods, task_of, PSD, tmp_path, monkeypatch):
    _, pb = mods
    task, c, meta = task_of(("draft_decode",))
    os.remove(os.path.join(task, "facts", "draft.json"))
    r, _ = verdict(pb, task, c, meta, hooks(PSD, meta), ("draft_decode",), tmp_path, monkeypatch)
    assert r["blocked"] and "facts/draft.json" in r["problems"][0]


@pytest.mark.parametrize("tamper,word", [
    (lambda s: s[0].__setitem__("select", [0, 6, 12, 18]), "select"),
    (lambda s: s[0]["draft"].__setitem__("runs", "candidate"), "runs 'candidate'"),
    (lambda s: s[6]["draft"].__setitem__("seed_from", 0), "seed from step 0"),
    (lambda s: s.__setitem__(slice(5, None), []), "cycle"),
    (lambda s: s[2].__setitem__("args", (s[2]["args"][0], s[2]["args"][1], KV(4))), "one KV object"),
])
def test_sequences_not_the_frameworks_are_blocked(mods, task_of, PSD, tmp_path, monkeypatch, tamper, word):
    _, pb = mods
    task, c, meta = task_of(("draft_decode",))
    hk = hooks(PSD, meta)
    inner = hk.probe_sequences

    def ps(env, kind, phase, steps):
        s = inner(env, kind, phase, steps)
        if kind == "cached":
            tamper(s)
        return s
    hk.probe_sequences = ps
    rk = types.SimpleNamespace(cases=hk, h=None, meta=meta, rank=0, world=1, task=task)
    seqs, blocked = pb.hook_sequences(rk, ("draft_decode",), 4, 2)
    assert "draft_decode" in blocked and word in blocked["draft_decode"], blocked


def test_candidate_step_without_window_blocks_when_the_contract_writes_kv(mods, task_of, PSD):
    _, pb = mods
    task, c, meta = task_of(("draft_decode",))
    rk = types.SimpleNamespace(cases=hooks(PSD, meta), h=None, meta=meta, rank=0, world=1, task=task)
    assert not pb.hook_sequences(rk, ("draft_decode",), 4, 2)[1]
    seqs, blocked = pb.hook_sequences(rk, ("draft_decode",), 4, 2, lay={"kv_fmt": "bf16"})
    assert "without its KV window" in blocked["draft_decode"]


def test_hook_phase_refusals_drafter_static(mods, tmp_path):
    _, pb = mods
    p = str(tmp_path / "h.py")
    full = ("def probe_sequences(env, kind, phase, steps):\n    return []\n"
            "def call(a):\n    return a\n"
            "def call_native(a):\n    return a\n"
            "draft_seed = draft_carry = draft_bind = call\n")
    F.write(p, full)
    assert pb.hook_phase_refusals(p, ["draft_extend", "draft_decode"]) == []
    F.write(p, full.replace("draft_seed = draft_carry = draft_bind = call\n", "draft_seed = call\n"))
    got = pb.hook_phase_refusals(p, ["draft_decode"])
    assert len(got) == 1 and "['draft_carry', 'draft_bind']" in got[0][1]
    F.write(p, "from x import *\n" + full.replace("def call_native(a):\n    return a\n", ""))
    assert pb.hook_phase_refusals(p, ["draft_decode"]) == []          # not settled by the source: left to the run
    F.write(p, "PROBE_PHASES = ('decode',)\n" + full)
    assert "leave draft_decode out" in pb.hook_phase_refusals(p, ["decode", "draft_decode"])[0][1]


def test_no_call_problem_text_is_judge_runs(mods):
    # judge() lets the hand-over lead when the run's only problem is "no probe call" (a sequence stopped at its native
    # sub-step); the text must stay Judge.run's
    import inspect
    _, pb = mods
    assert pb.NO_CALL_PROBLEM in inspect.getsource(pb.Judge.run)


# ---------------------------------------------------------------------------
# stage / port phase declarations (MKDRAFT3-G2 follow-up): a correct drafter whose top-k stage exists on the extend
# only is fixable; every declaration is checked; nothing is hidden
# ---------------------------------------------------------------------------

BOTH = ("draft_extend", "draft_decode")


def test_extend_only_stage_is_not_required_on_decode(mods, task_of, PSD, tmp_path, monkeypatch):
    # the correct drafter of test_correct_candidate_passes[both] relies on it; without the declarations the same
    # records fail probe_ports (seed.pos / seed.seed_out missing on every decode call: the rule as before)
    _, pb = mods
    task, c, meta = task_of(BOTH)
    hk = hooks(PSD, meta)
    res = rank_records(pb, task, meta, hk, BOTH, tmp_path, 1, monkeypatch)
    recs = {"tp": 1, "configs": [{"blocks": "all", "ranks": {0: res}}]}
    jp6 = {p: {"written": 8, "changed": True, "err": 1.0} for p in BOTH}
    r = pb.judge(task, recs, c, None, family=FAMILY, steps=4, phases=BOTH, jp6=jp6)
    assert r["ok"], r["problems"]
    st = json.load(open(os.path.join(c, "stages.json")))
    for s_ in st["stages"]:
        s_.pop("phases", None)
        for p in s_["inputs"]:
            p.pop("phases", None)
    json.dump(st, open(os.path.join(c, "stages.json"), "w"))
    r = pb.judge(task, recs, c, None, family=FAMILY, steps=4, phases=BOTH, jp6=jp6)
    assert not r["ok"] and r["category"] == "probe_ports" and "seed.pos" in r["problems"][0]


def test_stage_phases_from_stage_io(mods, task_of, PSD, tmp_path, monkeypatch):
    # STAGE_IO[sid]["phases"] declares as stages.json does; both given must agree
    _, pb = mods
    task, c, meta = task_of(BOTH)
    st = json.load(open(os.path.join(c, "stages.json")))
    st["stages"][0].pop("phases")
    json.dump(st, open(os.path.join(c, "stages.json"), "w"))
    src = open(os.path.join(c, "ref_stages.py")).read()
    io = src + '\nSTAGE_IO["seed"]["phases"] = ["draft_extend"]\n'
    open(os.path.join(c, "ref_stages.py"), "w").write(io)
    assert pb.contract_phase_problems(pb.Contract(c), BOTH, task) == []
    assert not pb.stage_applies(pb.contract_phase_decl(pb.Contract(c)), "seed", "draft_decode")
    st["stages"][0]["phases"] = ["draft_extend", "draft_decode"]
    json.dump(st, open(os.path.join(c, "stages.json"), "w"))
    assert "STAGE_IO phases" in pb.contract_phase_problems(pb.Contract(c), BOTH, task)[0]


@pytest.mark.parametrize("edit,word", [
    (lambda st: st[0].__setitem__("phases", ["decode"]), "not a phase of the task"),
    (lambda st: st[0].__setitem__("phases", []), "not a non-empty list"),
    (lambda st: st[0].__setitem__("phases", "draft_extend"), "not a non-empty list"),
    (lambda st: st[1]["inputs"][1].__setitem__("phases", ["target_verify"]), "not a phase of the task"),
    (lambda st: (st[1].__setitem__("phases", ["draft_extend"]),
                 st[1]["inputs"][1].__setitem__("phases", ["draft_decode"])), "outside its stage's"),
    (lambda st: (st[0].__setitem__("phases", ["draft_extend"]), st[1].__setitem__("phases", ["draft_extend"]),
                 [p.pop("phases", None) for p in st[1]["inputs"]]),
     "no stage applies to the declared phase draft_decode"),
])
def test_unusable_phase_declarations_block(mods, task_of, PSD, tmp_path, monkeypatch, edit, word):
    _, pb = mods
    task, c, meta = task_of(BOTH)
    st = json.load(open(os.path.join(c, "stages.json")))
    edit(st["stages"])
    json.dump(st, open(os.path.join(c, "stages.json"), "w"))
    probs = pb.contract_phase_problems(pb.Contract(c), BOTH, task)
    assert probs and word in probs[0], probs
    r = pb.judge(task, {"tp": 1, "configs": []}, c, None, family=FAMILY, steps=4, phases=BOTH)
    assert r["blocked"] and not r["ok"] and word in r["problems"][0]
    # run() refuses before any GPU leg (no hook / copy / rank process is reached)
    ws = os.path.join(str(tmp_path), "ws_run")
    import shutil
    shutil.copytree(task, ws)
    F.write(os.path.join(ws, "layer_hooks.py"),
            "def probe_sequences(env, kind, phase, steps):\n    return []\n"
            "call = call_native = draft_seed = draft_carry = draft_bind = probe_sequences\n")
    monkeypatch.setattr(pb, "Contract", pb.Contract)
    rr = pb.run(ws, c, phases=BOTH, work=os.path.join(str(tmp_path), "pw"))
    assert rr["blocked"] and any(word in p for p in rr["problems"]), rr["problems"]


@pytest.mark.parametrize("variant", ["export_foreign", "undeclared"])
def test_port_exported_where_it_does_not_apply_fails(mods, task_of, PSD, tmp_path, monkeypatch, variant):
    # the extend-only top-k stage computed and exported on a decode step (and a decode-only port on the extend):
    # never ignored -- probe_ports naming the declaration
    _, pb = mods
    task, c, meta = task_of(BOTH)
    r, _ = verdict(pb, task, c, meta, hooks(PSD, meta, variant), BOTH, tmp_path, monkeypatch)
    assert not r["ok"] and not r.get("blocked") and r["category"] == "probe_ports", r["problems"][:3]
    assert any("applies to ['draft_extend'] only" in p for p in r["phase_ports"])
    if variant == "export_foreign":
        assert any("attn.seed_topk" in p and "phase draft_extend" in p for p in r["phase_ports"])


def target_phase_contract(tmp_path, decl_b=None):
    """A decode + target_verify task and a two-stage Contract; stage b carries ``decl_b`` (a stage ``phases``)."""
    task = F.make_task(str(tmp_path), phases=("decode", "target_verify"))
    c = os.path.join(str(tmp_path), "contract")
    b = {"id": "b", "inputs": [{"name": "a_out", "dtype": "fp32", "shape": "[w,4]"}],
         "outputs": [{"name": "b_out", "dtype": "fp32", "shape": "[w,4]"}], "numerics": {"b_out": {"tol": 0.01}}}
    if decl_b is not None:
        b["phases"] = decl_b
    stages = {"stages": [
        {"id": "a", "inputs": [{"name": "a_in", "dtype": "fp32", "shape": "[w,4]"}],
         "outputs": [{"name": "a_out", "dtype": "fp32", "shape": "[w,4]"}], "numerics": {"a_out": {"tol": 0.01}}}, b]}
    F.write(os.path.join(c, "stages.json"), json.dumps(stages))
    F.write(os.path.join(c, "ref_stages.py"), 'STAGE_IO = {"a": {"ref": lambda S, k, X, r: (X[r]["a_in"].double() * 2,)},'
            '\n "b": {"ref": lambda S, k, X, r: (X[r]["a_out"].double() + 1,)}}\n')
    return task, c


def target_records(b_on_tv):
    def call(seq, step, b=True):
        x = torch.arange(4.0).reshape(1, 4) + step
        ports = {"a": {"a_in": x, "a_out": x * 2}}
        if b:
            ports["b"] = {"a_out": x * 2, "b_out": x * 2 + 1}
        return {"seq": seq, "step": step, "repeat": 0, "src": None, "width": 1, "exception": None, "error_word": 0,
                "sites": {}, "kv": None, "info": {"blocks": 1}, "ports": ports}
    calls = [call(s, k) for s in ("single", "cached", "fresh") for k in range(4)] + \
        [call(s, k, b=b_on_tv) for s in ("tv_single", "tv_cached", "tv_fresh") for k in range(4)]
    seqs = {"single": 1, "cached": 4, "fresh": 4, "tv_single": 1, "tv_cached": 4, "tv_fresh": 4}
    return {"tp": 1, "configs": [{"blocks": "1", "ranks": {0: {"calls": calls, "exit": 0, "sequences": seqs}}}]}


TV = ("decode", "target_verify")


def test_target_task_stage_phases_are_refused(mods, tmp_path, monkeypatch):
    # MKDRAFT3-LFIX B1 (replaces test_target_task_stage_phases, which asserted this hiding case PASSES): a target
    # task (decode + target_verify) whose Contract scopes stage b to decode, on records whose target_verify calls
    # export no b port -- before, b was simply not judged on target_verify. Now any phase declaration on a
    # non-drafter task is refused (blocked), in judge() and in run() before any GPU leg; never honoured.
    _, pb = mods
    task, c = target_phase_contract(tmp_path, ["decode"])
    jp6 = {p: {"written": 8, "changed": True, "err": 1.0} for p in TV}
    word = "accepted on a drafter task only"
    probs = pb.contract_phase_problems(pb.Contract(c), TV, task)
    assert probs and word in probs[0], probs
    r = pb.judge(task, target_records(False), c, None, steps=4, phases=TV, jp6=jp6)
    assert not r["ok"] and r["blocked"] and word in r["problems"][0], r["problems"]
    # the same declaration naming every phase of the task is refused too (a phases key on a non-drafter task)
    task2, c2 = target_phase_contract(tmp_path / "all", list(TV))
    r = pb.judge(task2, target_records(True), c2, None, steps=4, phases=TV, jp6=jp6)
    assert not r["ok"] and r["blocked"] and word in r["problems"][0], r["problems"]
    # without the declaration: judged as before (b required on every phase)
    task3, c3 = target_phase_contract(tmp_path / "none")
    assert pb.judge(task3, target_records(True), c3, None, steps=4, phases=TV, jp6=jp6)["ok"]
    r = pb.judge(task3, target_records(False), c3, None, steps=4, phases=TV, jp6=jp6)
    assert not r["ok"] and r["category"] == "probe_ports"
    # run() refuses before any GPU leg
    ws = os.path.join(str(tmp_path), "ws_run")
    import shutil
    shutil.copytree(task, ws)
    rr = pb.run(ws, c, phases=TV, work=os.path.join(str(tmp_path), "pw"))
    assert rr["blocked"] and any(word in p for p in rr["problems"]), rr["problems"]


def test_la_review_reproducer_is_refused(mods, tmp_path):
    # /tmp/la_rev/hide.py: the attention stage (+ its kv_write) scoped to decode on a decode + target_verify task
    _, pb = mods
    task = F.make_task(str(tmp_path), phases=TV)
    order = [{"id": "attn", "phases": ["decode"], "kv_write": {}, "inputs": [{"name": "x"}],
              "outputs": [{"name": "attn_out"}]},
             {"id": "residual", "inputs": [{"name": "attn_out"}], "outputs": [{"name": "y"}]}]
    C = types.SimpleNamespace(order=order, io={}, by_id={s["id"]: s for s in order})
    probs = pb.contract_phase_problems(C, list(TV), task)
    assert probs and "accepted on a drafter task only" in probs[0]
    assert pb.contract_phase_problems(C, list(TV)) != []          # no task to decide from: refused too


def test_drafter_sequences_enter_the_error_accumulation_chain(mods, task_of, PSD, tmp_path, monkeypatch):
    # chain_seq decides error_accumulation vs handoff_race when L1 fails (direct_gate.direct_verdict): the drafter
    # cached / fresh sequences get the chain as the target ones (their candidate steps)
    _, pb = mods
    task, c, meta = task_of(BOTH)
    r, _ = verdict(pb, task, c, meta, hooks(PSD, meta), BOTH, tmp_path, monkeypatch)
    assert r["ok"], r["problems"]
    ch = r["detail"]["configs"][0]["chain"]
    assert set(ch) == {"de_cycle_cached", "de_cycle_fresh", "dd_cycle_cached", "dd_cycle_fresh"}
    for name, steps in ch.items():
        for k, errs in steps.items():
            assert errs.get("attn") is not None and errs["attn"] <= 1e-5, (name, k, errs)
            assert ("seed" in errs) == (int(k) % 5 == 0)          # the top-k stage on the extend steps only
    assert r["stages"]["attn"]["chain"]["cases"] > 0 and r["stages"]["seed"]["chain"]["cases"] > 0


# ---------------------------------------------------------------------------
# MKDRAFT3-LFIX B1: on a drafter task a phase declaration is accepted only when, on every phase, the applying stages
# still produce every family output of that phase and write every KV pool the phase writes
# ---------------------------------------------------------------------------

def _C(order, io=None):
    return types.SimpleNamespace(order=order, io=io or {}, by_id={s["id"]: s for s in order})


def _st(sid, ins, outs, phases=None, **kw):
    d = dict({"id": sid, "inputs": [{"name": n} if isinstance(n, str) else n for n in ins],
              "outputs": [{"name": n} if isinstance(n, str) else n for n in outs]}, **kw)
    if phases is not None:
        d["phases"] = phases
    return d


def drafter_graph(**kw):
    """A drafter Contract shaped like the real one: entry -> attention (seed: the extend's own top-k stage, the
    decode's handed-over seed_topk) -> mlp -> the layer outputs; the KV writes in their own stages."""
    ex, dd = ["draft_extend"], ["draft_decode"]
    return [
        _st("entry", ["input_embeds", "hidden_prev"], ["x"]),
        _st("kv_store", ["x", "positions"], ["kv_row"], kv=True, kv_pools=kw.get("kv_pools_mqa", ["attn_mqa"])),
        _st("index_k_store", ["x"], ["index_key"], phases=kw.get("ik_phases", ex), kv=True,
            kv_pools=kw.get("kv_pools_ik", ["index_k"])),
        _st("indexer", ["x", "index_key"], ["seed_out"], phases=ex),
        _st("attn", ["x", "kv_row", {"name": "seed_out", "phases": ex}, {"name": "seed_topk", "phases": dd}],
            ["attn_out"], kv=True, kv_pools=[]),
        _st("mlp", ["attn_out", "hidden_prev"], ["mlp_out", "residual_out"]),
    ]


def test_drafter_graph_declarations_accepted(mods, task_of):
    _, pb = mods
    task, c, meta = task_of(BOTH)
    assert pb.contract_phase_problems(_C(drafter_graph()), BOTH, task) == []


@pytest.mark.parametrize("edit,word", [
    # the review's drafter case: everything but one trivial stage scoped to draft_extend
    (lambda o: [(s.__setitem__("phases", ["draft_extend"]), [p.pop("phases", None) for p in s["inputs"]])
                for s in o if s["id"] != "entry"], "is not produced"),
    # the mlp (a layer output) hidden from draft_decode
    (lambda o: o[5].__setitem__("phases", ["draft_extend"]), "layer output mlp.mlp_out is not produced"),
    # a data port of a running stage declared away (not a family phase-specific port)
    (lambda o: o[4]["inputs"][1].__setitem__("phases", ["draft_extend"]), "attn port kv_row is declared"),
    # a stage dropped on decode whose output a running stage reads there
    (lambda o: o[0].__setitem__("phases", ["draft_extend"]), "but stage entry is declared"),
    # the extend's seed_out not produced on the extend
    (lambda o: o[3]["outputs"][0].__setitem__("name", "topk_ids"), "outputs the family output seed_out"),
    # seed_topk read on the extend
    (lambda o: o[4]["inputs"][3].pop("phases"), "reads the layer input seed_topk"),
    # KV: the attn_mqa writer scoped to draft_extend (draft_decode writes attn_mqa)
    (lambda o: o[1].__setitem__("phases", ["draft_extend"]), "writes the KV pool(s) ['attn_mqa']"),
    # KV: a KV stage without kv_pools while a KV stage is phase-scoped
    (lambda o: o[1].pop("kv_pools"), "must declare \"kv_pools\""),
    # KV: a pool the family does not have
    (lambda o: o[2].__setitem__("kv_pools", ["index_cache"]), "must declare \"kv_pools\""),
])
def test_drafter_graph_hiding_declarations_refused(mods, task_of, edit, word):
    _, pb = mods
    task, c, meta = task_of(BOTH)
    o = drafter_graph()
    edit(o)
    probs = pb.contract_phase_problems(_C(o), BOTH, task)
    assert any(word in p for p in probs), probs


def test_drafter_graph_pools_follow_seed_reuse(mods, task_of):
    # without seed reuse draft_decode runs its own indexer and writes index_k too: an extend-only index_k writer is
    # refused; unknown facts: every pool on every phase (stricter)
    _, pb = mods
    task, c, meta = task_of(BOTH)
    fp = os.path.join(task, "facts", "draft.json")
    f = json.load(open(fp))
    f["seed"]["reuse"] = False
    json.dump(f, open(fp, "w"))
    probs = pb.contract_phase_problems(_C(drafter_graph()), BOTH, task)
    assert any("phase draft_decode writes the KV pool(s) ['index_k']" in p for p in probs), probs
    os.remove(fp)
    tm = json.load(open(os.path.join(task, "meta.json")))
    tm["mt"].pop("draft", None)
    json.dump(tm, open(os.path.join(task, "meta.json"), "w"))
    probs = pb.contract_phase_problems(_C(drafter_graph()), BOTH, task)
    assert any("phase draft_decode writes the KV pool(s) ['index_k']" in p for p in probs), probs


def test_drafter_declarations_without_family_or_task_refused(mods, task_of):
    _, pb = mods
    task, c, meta = task_of(BOTH)
    assert pb.contract_phase_problems(_C(drafter_graph()), BOTH, None)
    os.remove(os.path.join(task, "run", "family.json"))
    probs = pb.contract_phase_problems(_C(drafter_graph()), BOTH, task)
    assert probs and "run/family.json" in probs[0]
    # no declaration at all: nothing to decide, [] as before (with or without a task)
    o = drafter_graph()
    for s_ in o:
        s_.pop("phases", None)
        for p in s_["inputs"] + s_["outputs"]:
            p.pop("phases", None)
    assert pb.contract_phase_problems(_C(o), BOTH, task) == [] == pb.contract_phase_problems(_C(o), BOTH)


# ---------------------------------------------------------------------------
# MKDRAFT3-LFIX m2: the drafter chain never replays a stale KV write over a native step's rewrite
# ---------------------------------------------------------------------------

LAY = {"kv_strides": {"page": 16, "head": 8, "pos": 4, "v_offset": 2}, "kv_fmt": "bf16", "kv_heads": 2, "qk": 2,
       "v": 2, "block_size": 2}
KV_REFS = '''import torch


def _pages_sum(S, key, r):
    ex = S.step(r, key)["extra"]
    return sum(float(w["pages"].view(torch.bfloat16).double().sum()) for w in ex["kv_window"])


def _ref(S, key, X, r):
    return (X[r]["x"].double() + _pages_sum(S, key, r),)


def _kv_ref(S, key, X, r):
    v = float(X[r]["x"].reshape(-1)[0])
    return torch.full((1, 2, 2), v, dtype=torch.float64), torch.full((1, 2, 2), v, dtype=torch.float64)


STAGE_IO = {"attn": {"ref": _ref, "kv_ref": _kv_ref}}
'''


class _ChainS:
    def __init__(self):
        self.calls = {}

    def add(self, key, per_rank):
        i = 10 ** 6 + len(self.calls)
        self.calls[i] = per_rank
        return i

    def step(self, r, i):
        return self.calls[i][r]


def _page(vals):
    """A [3 blocks, 32 bytes] page set (block size 2) with ``vals`` {slot: value} written as K = V = value."""
    pg = torch.zeros(3, 32, dtype=torch.uint8)
    pb = _ChainPB[0]
    for slot, v in vals.items():
        full = torch.full((2, 2), float(v), dtype=torch.float64)
        pb.kv_write_row(pg[slot // 2], LAY, slot % 2, full, full)
    return pg


_ChainPB = []


def _chain_call(step, slot, pre_vals, x, drafter=True, phase="draft_decode"):
    """A candidate call writing ``slot`` (K = V = x, what the correct kernel and kv_ref both write) on top of the
    KV state ``pre_vals``; its y port = x + the sum of the KV state it read (the correct output)."""
    pre = _page(pre_vals)
    post = pre.clone()
    full = torch.full((2, 2), float(x), dtype=torch.float64)
    _ChainPB[0].kv_write_row(post[slot // 2], LAY, slot % 2, full, full)
    xs = torch.tensor([[float(x)]])
    y = xs.double() + float(pre.view(torch.bfloat16).double().sum())
    c = {"seq": "dd_cycle_cached", "step": step, "repeat": 0, "src": None, "width": 1, "exception": None,
         "error_word": 0, "sites": {}, "info": {"blocks": 1}, "ports": {"attn": {"x": xs, "y": y.float()}},
         "kv": {"slots": [slot], "seq_lens": [slot + 1], "block_size": 2,
                "windows": [{"seq_len": slot + 1, "first_block": 0, "base": 0, "n": 3}], "pre": [pre],
                "post_slot": [post[slot // 2]], "slot_changed": [True], "poisoned": False, "outside_changed": 0}}
    if drafter:
        c["draft"] = {"seq": "dd_cycle_cached", "step": step, "phase": phase, "cycle": step // 3, "sub": step % 3,
                      "runs": "candidate"}
    return c


def test_drafter_chain_uses_the_kv_a_native_extend_rewrote(mods, tmp_path):
    """Cycle 0's decode (step 1, candidate) writes slot 4; cycle 1's draft_extend (step 3, NATIVE: no call record)
    rewrites slot 4 with its own row; cycle 1's decode (step 4) reads that row. The correct candidate's chain must
    replay nothing over it: no chain error, no error_accumulation finding (before: cycle 0's chain write was
    replayed over the native row -- a false finding)."""
    _, pb = mods
    _ChainPB[:] = [pb]
    c = os.path.join(str(tmp_path), "contract")
    F.write(os.path.join(c, "stages.json"), json.dumps({"stages": [
        {"id": "attn", "inputs": [{"name": "x", "dtype": "fp32", "shape": "[w,1]"}],
         "outputs": [{"name": "y", "dtype": "fp32", "shape": "[w,1]"}], "numerics": {"y": {"tol": 1e-3}},
         "kv_write": {"layout": LAY, "numerics": {"tol": 1e-2}}}]}))
    F.write(os.path.join(c, "ref_stages.py"), KV_REFS)
    Cn = pb.Contract(c)
    s1 = _chain_call(1, 4, {0: 0.5, 1: 0.25}, 1.0)
    s4 = _chain_call(4, 5, {0: 0.5, 1: 0.25, 4: 7.0}, 2.0)          # slot 4 = the native extend's row
    J = pb.Judge(Cn, _ChainS(), {"tol": 1e-3}, {})
    ch = J.chain_seq("1", "dd_cycle_cached", {1: {0: s1}, 4: {0: s4}})
    assert ch[1]["attn"] <= 1e-6 and ch[4]["attn"] <= 1e-6, ch
    J.accumulation({"configs": [{"blocks": "1", "chain": {"dd_cycle_cached": ch}}]})
    assert not J.findings, J.findings
    # the kernel's own later write at the same row still gets the chain's replay (rows nothing else rewrote)
    s4b = _chain_call(4, 5, {0: 0.5, 1: 0.25, 4: 1.0}, 2.0)
    ch = pb.Judge(Cn, _ChainS(), {"tol": 1e-3}, {}).chain_seq("1", "dd_cycle_cached", {1: {0: s1}, 4: {0: s4b}})
    assert ch[4]["attn"] <= 1e-6
    # target records (no drafter plan): unchanged -- the chain replays its writes as before
    t1, t4 = (dict(_chain_call(1, 4, {0: 0.5, 1: 0.25}, 1.0, drafter=False), seq="cached"),
              dict(_chain_call(4, 5, {0: 0.5, 1: 0.25, 4: 7.0}, 2.0, drafter=False), seq="cached"))
    ch = pb.Judge(Cn, _ChainS(), {"tol": 1e-3}, {}).chain_seq("1", "cached", {1: {0: t1}, 4: {0: t4}})
    assert ch[4]["attn"] > 1e-3


def test_drafter_accumulation_series_per_phase(mods, tmp_path):
    # an extend step's error is no earlier point of the decode steps' growth (and the reverse)
    _, pb = mods
    c = os.path.join(str(tmp_path), "contract")
    F.write(os.path.join(c, "stages.json"), json.dumps({"stages": [{"id": "b", "inputs": [{"name": "a"}],
                                                                   "outputs": [{"name": "y"}]}]}))
    F.write(os.path.join(c, "ref_stages.py"), "STAGE_IO = {}\n")
    J = pb.Judge(pb.Contract(c), None, {"tol": 0.01}, {})
    ch = {0: {"b": 0.001}, 1: {"b": 0.02}, 5: {"b": 0.001}, 6: {"b": 0.02}}
    php = {0: "draft_decode", 1: "draft_extend", 5: "draft_decode", 6: "draft_extend"}
    J.accumulation({"configs": [{"blocks": "1", "chain": {"de_cycle_cached": ch},
                                 "chain_phase": {"de_cycle_cached": php}}]})
    assert not J.findings
    ch[6] = {"b": 0.05}                                          # the extend series grows: found
    J.accumulation({"configs": [{"blocks": "1", "chain": {"de_cycle_cached": ch},
                                 "chain_phase": {"de_cycle_cached": php}}]})
    assert J.findings and J.findings[0]["chain_err_by_step"] == {1: 0.02, 6: 0.05}
