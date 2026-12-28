"""MKCORR2-1: the probe's state checks on CPU -- the written values of EVERY cache against the native layer's (same
inputs, same cache state, the UT's kv_write rule), and the chain carrying every cache's written state to later steps."""
import importlib.util
import json
import os
import sys
import types

import pytest

import direct_fakes as F

torch = pytest.importorskip("torch")


@pytest.fixture
def mods():
    with F.judge_modules() as m:
        yield m


def _kut_rank_exec():
    """The KUT judge's rank_exec (the module a task vendors as mk_ut/rank_exec.py): its kv_write rule."""
    spec = importlib.util.spec_from_file_location("mkcorr2_rank_exec", os.path.join(F.KUT_JUDGE, "rank_exec.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    try:
        spec.loader.exec_module(m)
    finally:
        sys.modules.pop(spec.name, None)
    return m


# -- a fake two-cache layer: c0 / c1 bf16 [4 blocks, 2 rows, 2], the native layer writes x into c0 and 2x into c1 at
# -- the token's slot; a candidate subclass may write c0 wrong (by `delta`) or skip c1
class Native:
    def __init__(self, bufs):
        self.bufs = bufs

    def forward(self, x, slot):
        self.bufs["c0"][slot // 2, slot % 2] = x.to(torch.bfloat16)
        self.bufs["c1"][slot // 2, slot % 2] = (2 * x).to(torch.bfloat16)
        return x


class Cand(Native):
    delta, skip_c1 = 0.0, False

    def forward(self, x, slot):
        self.bufs["c0"][slot // 2, slot % 2] = (x + self.delta).to(torch.bfloat16)
        if not self.skip_c1:
            self.bufs["c1"][slot // 2, slot % 2] = (2 * x).to(torch.bfloat16)
        return x


def _fake(delta=0.0, skip_c1=False):
    bufs = {n: torch.zeros(4, 2, 2, dtype=torch.bfloat16) for n in ("c0", "c1")}
    layer = Cand(bufs)
    layer.delta, layer.skip_c1 = delta, skip_c1
    cache_objs = [types.SimpleNamespace(name=n, block_size=2, uses_slot_mapping=True, geom={}, tokens_per_entry=1)
                  for n in ("c0", "c1")]
    env = types.SimpleNamespace(layer=layer, fresh_kv=None, caches=cache_objs)
    C = types.SimpleNamespace(env=env, sigs=None)

    def kv_of(slot):
        return types.SimpleNamespace(bufs={n: (b, b) for n, b in bufs.items()},
                                     tables={n: torch.tensor([[0, 1, 2, 3]]) for n in bufs},
                                     slots={n: torch.tensor([slot]) for n in bufs}, seq_lens=torch.tensor([slot + 1]),
                                     q=1)

    cases = types.SimpleNamespace(
        _C=C,
        call=lambda args: env.layer.forward(*args[0]),
        kv_written=lambda args: {n: b[1].float().clone() for n, b in args[2].bufs.items()},
        kv_format=lambda: {"c0": "bf16", "c1": "bf16"})
    return cases, layer, bufs, kv_of


PROBE = types.SimpleNamespace(begin=lambda: None, take=lambda: {"ports": {}, "info": {}, "error": 0, "sites": {}})


def _case(kv_of, slot, x):
    return {"args": ((torch.full((2,), float(x)), slot), {}, kv_of(slot)), "src": None,
            "mwin": {n: [{"seq_len": slot + 1, "first_block": 0, "n": slot // 2 + 1}] for n in ("c0", "c1")}}


def _target():
    return f"{Native.__module__}:{Native.__qualname__}"


@pytest.mark.parametrize("delta,skip_c1,bad", [(0.0, False, set()), (0.5, False, {"c0"}), (0.0, True, {"c1"})])
def test_rank_compares_every_cache_with_the_native_layer(mods, delta, skip_c1, bad):
    # a two-cache layer: each cache's written values are judged against the native layer's write from the same state
    # (the UT kv_write rule), the kernel's own state is what stays for the next step, the native bytes are recorded
    _, pb = mods
    cases, layer, bufs, kv_of = _fake(delta, skip_c1)
    nat = pb.NativeWrites(cases, _kut_rank_exec(), None, _target())
    for slot in range(3):
        rec = pb.probe_call(cases, PROBE, _case(kv_of, slot, slot + 1), None, None, nat=nat)
        res = rec["kv"]["native"]
        assert res.get("error") is None, res
        assert {n for n, c in res["caches"].items() if not c["ok"]} == bad, res
        assert type(layer) is Cand                                 # the candidate class is back
        assert float(bufs["c0"][slot // 2, slot % 2, 0]) == pytest.approx(slot + 1 + delta, abs=0.02)
        assert float(bufs["c1"][slot // 2, slot % 2, 0]) == (0.0 if skip_c1 else 2.0 * (slot + 1))
        carried = {(e["buf"], e["blk"]) for e in res["carry"]}
        assert ("c0", slot // 2) in carried and ("c1", slot // 2) in carried
        e = next(e for e in res["carry"] if e["buf"] == "c1" and e["blk"] == slot // 2)
        nat_rows = e["nat"].view(torch.bfloat16).reshape(2, 2)
        assert float(nat_rows[slot % 2, 0]) == 2.0 * (slot + 1)     # the native layer's write, not the kernel's


def test_rank_native_check_error_is_recorded_and_state_kept(mods):
    _, pb = mods
    cases, layer, bufs, kv_of = _fake(0.5)
    nat = pb.NativeWrites(cases, _kut_rank_exec(), None, "no.such.module:Layer")
    rec = pb.probe_call(cases, PROBE, _case(kv_of, 0, 1), None, None, nat=nat)
    assert "native" in rec["kv"] and rec["kv"]["native"]["error"]
    assert type(layer) is Cand and float(bufs["c0"][0, 0, 0]) == 1.5


# -- judge side ----------------------------------------------------------------------------------------------------
REFS = '''import torch
def _win(S, key, r):
    ex = S.step(r, key)["extra"]
    ents = ex.get("kv_caches") or []
    tot = torch.zeros(2, dtype=torch.float64)
    for e in ents:
        for w in e.get("kv_window") or []:
            tot = tot + w["pages"].double().reshape(-1, 2).sum(0)
    return tot
STAGE_IO = {
    "a": {"ref": lambda S, key, X, r: (X[r]["x"].double() + _win(S, key, r),), "kv": True},
}
'''
STAGES = {"stages": [
    {"id": "a", "kv": True, "inputs": [{"name": "x", "dtype": "fp32", "shape": "[w,2]"}],
     "outputs": [{"name": "y", "dtype": "fp32", "shape": "[w,2]"}], "numerics": {"y": {"tol": 0.01}}},
]}


@pytest.fixture
def jsetup(mods, tmp_path, monkeypatch):
    dg, pb = mods
    stub = sys.modules["ref_lib"]
    # the captured step's extra: one record per cache (layer_capture.kv_entries format), its window replaced per call
    monkeypatch.setattr(stub.Session, "extra", lambda self, rank, i: {"kv_caches": [
        {"key": n, "kv_window": [{"seq_len": 1, "first_block": 0}], "block_size": 2,
         "slot_mapping": torch.tensor([0])} for n in ("c0", "c1")]}, raising=True)
    task = F.make_task(str(tmp_path))
    c = os.path.join(str(tmp_path), "contract")
    F.write(os.path.join(c, "stages.json"), json.dumps(STAGES))
    F.write(os.path.join(c, "ref_stages.py"), REFS)
    return pb, task, c


def _blocks(vals):
    """[4, 2, 2] bf16 cache, row t (block t // 2, pos t % 2) = vals[t] in both elements."""
    b = torch.zeros(4, 2, 2, dtype=torch.bfloat16)
    for t, v in enumerate(vals):
        b[t // 2, t % 2] = v
    return b


def _mcall(seq, step, kernel_rows, native_rows, ok=None, x=1.0):
    """Step ``step`` of a multi-cache sequence: the kernel wrote ``kernel_rows`` (c0, earlier steps: what this step's
    window reads), the native layer ``native_rows``; the kernel's output is right on ITS state (local check passes)."""
    pre = _blocks(kernel_rows[:step])
    n = step // 2 + 1
    y = torch.full((1, 2), x) + pre[:n].double().reshape(-1, 2).sum(0).float()
    nat_post = _blocks(native_rows[:step + 1])
    ker_post = _blocks(kernel_rows[:step + 1])
    blk = step // 2
    mask = (nat_post[blk].view(torch.uint8) != pre[blk].view(torch.uint8)) | \
           (ker_post[blk].view(torch.uint8) != pre[blk].view(torch.uint8))
    caches = {}
    for name in ("c0", "c1"):
        caches[name] = {"slots": [step], "block_size": 2, "windows": [{"seq_len": step + 1, "first_block": 0, "n": n}],
                        "pre": [pre[:n].clone() if name == "c0" else torch.zeros(n, 2, 2, dtype=torch.bfloat16)],
                        "phys": [list(range(n))], "outside_changed": 0, "checked": True, "changed_blocks": 1,
                        "tokens_per_entry": 1, "slot_changed": [True]}
    ok = {"c0": True, "c1": True} if ok is None else ok
    native = {"error": None,
              "caches": {k: {"ok": v, "frac": 0.0, "note": "fake"} for k, v in ok.items()},
              "carry": [{"buf": "c0", "blk": blk, "mask": mask.reshape(-1).to(torch.uint8),
                         "nat": nat_post[blk].contiguous().view(torch.uint8).reshape(-1).clone()}]}
    return {"seq": seq, "step": step, "repeat": 0, "src": 0, "width": 1, "exception": None, "error_word": 0,
            "sites": {}, "info": {"blocks": 1},
            "kv": {"multi": True, "caches": caches, "seq_lens": [step + 1], "native": native},
            "ports": {"a": {"x": torch.full((1, 2), x), "y": y}}}


def _mrecs(kernel_rows, native_rows, ok_at=None):
    calls = []
    for seq in ("single", "cached", "fresh"):
        for k in range(4):
            calls.append(_mcall(seq, k, kernel_rows, native_rows, ok=(ok_at or {}).get((seq, k))))
    return {"tp": 1, "configs": [{"blocks": "1", "ranks": {0: {"calls": calls, "exit": 0,
                                                              "sequences": {"single": 4, "cached": 4, "fresh": 4}}}}]}


def _mjudge(pb, task, c, recs):
    return pb.judge(task, recs, c, None, steps=4, jp6={"decode": {"written": 8, "changed": True, "err": 1.0}})


def test_judge_fails_a_cache_whose_written_values_differ_from_native(jsetup):
    pb, task, c = jsetup
    same = [1.0, 2.0, 3.0, 4.0]
    r = _mjudge(pb, task, c, _mrecs(same, same))
    assert r["ok"], r["problems"]
    r = _mjudge(pb, task, c, _mrecs(same, same, ok_at={("cached", 2): {"c0": True, "c1": False}}))
    assert not r["ok"] and r["category"] == "state_write", r
    assert any("c1" in p and "native" in p for p in r["problems"]), r["problems"]


def test_judge_fails_a_call_without_its_native_record(jsetup):
    pb, task, c = jsetup
    same = [1.0, 2.0, 3.0, 4.0]
    recs = _mrecs(same, same)
    recs["configs"][0]["ranks"][0]["calls"][5]["kv"].pop("native")
    r = _mjudge(pb, task, c, recs)
    assert not r["ok"] and r["category"] == "state_write" and any("native" in p for p in r["problems"]), r
    recs = _mrecs(same, same)
    recs["configs"][0]["ranks"][0]["calls"][5]["kv"]["native"] = {"error": "boom", "caches": {}, "carry": []}
    r = _mjudge(pb, task, c, recs)
    assert not r["ok"] and any("boom" in p for p in r["problems"]), r["problems"]


def test_chain_carries_every_caches_written_state(jsetup):
    # the kernel writes c0 slightly wrong at step 0 (within the write rule here: ok True), and reads its own rows at the
    # later steps: its outputs are right on its own state (local checks pass). The chain must read the NATIVE rows
    # written at the earlier steps (the reference state), so the later steps' chain error is the wrong row's effect.
    pb, task, c = jsetup
    native = [1.0, 2.0, 3.0, 4.0]
    kernel = [1.5, 2.0, 3.0, 4.0]
    r = _mjudge(pb, task, c, _mrecs(kernel, native))
    ch = r["detail"]["configs"][0]["chain"]
    for seq in ("cached", "fresh"):
        assert ch[seq][0]["a"] < 1e-9, ch[seq]
        assert all(ch[seq][k]["a"] > 0.01 for k in (1, 2, 3)), ch[seq]       # above the stage tol at every later step
    r = _mjudge(pb, task, c, _mrecs(native, native))
    ch = r["detail"]["configs"][0]["chain"]
    assert all(e["a"] < 1e-9 for seq in ("cached", "fresh") for e in ch[seq].values()), ch


SREFS = '''import torch
def _win(S, key, r):
    tot = torch.zeros(2, dtype=torch.float64)
    for w in S.step(r, key)["extra"].get("kv_window") or []:
        tot = tot + w["pages"].double().reshape(-1, 2).sum(0)
    return tot
STAGE_IO = {
    "a": {"ref": lambda S, key, X, r: (X[r]["x"].double() + _win(S, key, r),), "kv": True},
}
'''


def _scall(seq, step, kernel_rows, native_rows, phys=True):
    """A single paged cache without a kv_write form (no kv_ref: e.g. a packed / state cache): the native carry only."""
    c = _mcall(seq, step, kernel_rows, native_rows)
    m = c["kv"]["caches"]["c0"]
    kv = {"slots": m["slots"], "seq_lens": [step + 1], "block_size": 2,
          "windows": [{"seq_len": step + 1, "first_block": 0, "base": 0, "n": step // 2 + 1}], "pre": m["pre"],
          "post_slot": [], "slot_changed": [True], "poisoned": False, "outside_changed": 0,
          "native": dict(c["kv"]["native"], caches={"kv": {"ok": True, "frac": 0.0, "note": "fake"}},
                         carry=[dict(e, buf="kv") for e in c["kv"]["native"]["carry"]])}
    if phys:
        kv["phys"] = [list(range(step // 2 + 1))]
    c["kv"] = kv
    return c


@pytest.fixture
def ssetup(mods, tmp_path):
    dg, pb = mods
    task = F.make_task(str(tmp_path))
    c = os.path.join(str(tmp_path), "contract")
    F.write(os.path.join(c, "stages.json"), json.dumps(STAGES))
    F.write(os.path.join(c, "ref_stages.py"), SREFS)
    return pb, task, c


def _srecs(kernel_rows, native_rows, phys=True):
    calls = [_scall(seq, k, kernel_rows, native_rows, phys) for seq in ("single", "cached", "fresh") for k in range(4)]
    return {"tp": 1, "configs": [{"blocks": "1", "ranks": {0: {"calls": calls, "exit": 0,
                                                              "sequences": {"single": 4, "cached": 4, "fresh": 4}}}}]}


def test_chain_carries_a_single_cache_without_kv_ref(ssetup):
    pb, task, c = ssetup
    native, kernel = [1.0, 2.0, 3.0, 4.0], [1.5, 2.0, 3.0, 4.0]
    r = _mjudge(pb, task, c, _srecs(kernel, native))
    ch = r["detail"]["configs"][0]["chain"]
    assert all(ch["cached"][k]["a"] > 0.01 for k in (1, 2, 3)), ch["cached"]
    r = _mjudge(pb, task, c, _srecs(native, native))
    assert r["ok"], r["problems"]
    assert all(e["a"] < 1e-9 for seq in ("cached", "fresh") for e in r["detail"]["configs"][0]["chain"][seq].values())


def test_chain_without_a_block_map_is_unjudged_not_passed(ssetup):
    pb, task, c = ssetup
    native, kernel = [1.0, 2.0, 3.0, 4.0], [1.5, 2.0, 3.0, 4.0]
    r = _mjudge(pb, task, c, _srecs(kernel, native, phys=False))
    assert any(f["category"] == "chain_unjudged" for f in r["findings"]), r["findings"]


# -- review fixes (REVIEW_state_gap.md) ----------------------------------------------------------------------------
def test_r1_an_instance_forward_is_refused_not_compared_with_itself(mods):
    # an instance-level forward survives the class switch: the "native" call would be the candidate's own code
    _, pb = mods
    cases, layer, bufs, kv_of = _fake(0.5)
    inner = layer.forward
    layer.forward = lambda *a, **k: inner(*a, **k)
    nat = pb.NativeWrites(cases, _kut_rank_exec(), None, _target())
    res = pb.probe_call(cases, PROBE, _case(kv_of, 0, 1), None, None, nat=nat)["kv"]["native"]
    assert res["error"] and "own forward" in res["error"] and not res["caches"]


def test_r1_a_native_call_that_publishes_ports_ran_the_candidate(mods):
    _, pb = mods
    cases, layer, bufs, kv_of = _fake(0.5)
    sink = {"ports": {}}

    def native_fwd(self, x, slot):                  # a 'native' path that reaches the candidate's kernel code
        sink["ports"] = {"a": {"y": x}}
        return Native.forward(self, x, slot)
    probe = types.SimpleNamespace(begin=lambda: sink.update(ports={}),
                                  take=lambda: {"ports": sink["ports"], "info": {}, "error": 0, "sites": {}})
    NativeP = type("NativeP", (Native,), {"forward": native_fwd})
    CandP = type("CandP", (NativeP,), {"forward": Cand.forward})
    layer.__class__ = CandP
    nat = pb.NativeWrites(cases, _kut_rank_exec(), None, f"{NativeP.__module__}:{NativeP.__qualname__}", probe=probe)
    res = pb.probe_call(cases, probe, _case(kv_of, 0, 1), None, None, nat=nat)["kv"]["native"]
    assert res["error"] and "published probe ports" in res["error"], res
    assert type(layer) is CandP


def test_r3_a_bound_cache_outside_kv_format_is_an_error(mods):
    _, pb = mods
    cases, layer, bufs, kv_of = _fake(0.0)
    cases.kv_format = lambda: {"c0": "bf16"}
    cases.kv_written = lambda args: {"c0": args[2].bufs["c0"][1].float().clone()}
    nat = pb.NativeWrites(cases, _kut_rank_exec(), None, _target())
    res = pb.probe_call(cases, PROBE, _case(kv_of, 0, 1), None, None, nat=nat)["kv"]["native"]
    assert res["error"] and "c1" in res["error"], res


def test_r5_native_side_effects_on_the_instance_are_undone(mods):
    _, pb = mods
    cases, layer, bufs, kv_of = _fake(0.0)

    def native_fwd(self, x, slot):
        self.steps_seen = getattr(self, "steps_seen", 0) + 1
        return Native.forward(self, x, slot)
    NativeS = type("NativeS", (Native,), {"forward": native_fwd})
    layer.__class__ = type("CandS", (NativeS,), {"forward": Cand.forward})
    nat = pb.NativeWrites(cases, _kut_rank_exec(), None, f"{NativeS.__module__}:{NativeS.__qualname__}")
    res = pb.probe_call(cases, PROBE, _case(kv_of, 0, 1), None, None, nat=nat)["kv"]["native"]
    assert res["error"] is None and not hasattr(layer, "steps_seen")


def test_r6_ranks_skip_the_native_call_together(mods):
    _, pb = mods
    cases, layer, bufs, kv_of = _fake(0.0)
    calls = []
    real = cases.call
    cases.call = lambda args: (calls.append(1), real(args))[1]
    nat = pb.NativeWrites(cases, _kut_rank_exec(), None, _target(), agree=lambda ok: False)   # another rank failed
    res = pb.probe_call(cases, PROBE, _case(kv_of, 0, 1), None, None, nat=nat)["kv"]["native"]
    assert res["error"] and "not run" in res["error"] and len(calls) == 1      # the kernel's call only


def test_r2_an_unjudged_step_still_carries_its_native_writes(jsetup):
    # the kernel writes row 1 wrong; step 1's record cannot be carried (no block map): step 1 is unjudged, but its
    # native write must still reach step 2 (else step 2 is judged on the kernel's row: blind)
    pb, task, c = jsetup
    native, kernel = [1.0, 2.0, 3.0, 4.0], [1.0, 2.5, 3.0, 4.0]
    recs = _mrecs(kernel, native)
    for cl in recs["configs"][0]["ranks"][0]["calls"]:
        if cl["seq"] == "cached" and cl["step"] == 1:
            cl["kv"]["caches"]["c0"]["phys"] = None
            cl["kv"]["native"]["carry"].append(dict(cl["kv"]["native"]["carry"][0], buf="c0"))
    r = _mjudge(pb, task, c, recs)
    ch = r["detail"]["configs"][0]["chain"]["cached"]
    assert ch[1] == {"a": None} and ch[2]["a"] > 0.01, ch
    assert any(f["category"] == "chain_unjudged" for f in r["findings"])


def test_r1_witness_ignores_the_runtime_site_table(mods):
    # mk_runtime.probe keeps its site table across begin(): take() returns it on every call; only ports / notes of
    # the native call itself are evidence that the candidate's code ran
    _, pb = mods
    cases, layer, bufs, kv_of = _fake(0.5)
    probe = types.SimpleNamespace(begin=lambda: None,
                                  take=lambda: {"ports": {}, "info": {}, "error": 0, "sites": {"1": "attn"}})
    nat = pb.NativeWrites(cases, _kut_rank_exec(), None, _target(), probe=probe)
    res = pb.probe_call(cases, probe, _case(kv_of, 0, 1), None, None, nat=nat)["kv"]["native"]
    assert res["error"] is None and not res["caches"]["c0"]["ok"], res
    probe.take = lambda: {"ports": {}, "info": {"kernel": "mk_x_probe"}, "error": 0, "sites": {}}
    res = pb.probe_call(cases, probe, _case(kv_of, 1, 1), None, None, nat=nat)["kv"]["native"]
    assert res["error"] and "published" in res["error"], res


def test_a_slot_already_holding_the_native_write_counts_every_written_entry(mods):
    # T19 GPU run: a cached sequence's first step is seeded from its capture, so the current slot already holds the
    # value the native layer writes again. The kernel differs by one bf16 code on 1 of 8 entries (12.5%, inside the
    # UT rule's 25% budget): the rule must see 8 written entries, not only the 1 that changed (100%: a false FAIL);
    # a kernel 0.5 off on every entry still fails.
    _, pb = mods

    class N8:
        def __init__(self, bufs):
            self.bufs = bufs

        def forward(self, x, slot):
            for n in self.bufs:
                self.bufs[n][slot // 2, slot % 2] = x.to(torch.bfloat16)
            return x

    class C8(N8):
        bump, far = False, False

        def forward(self, x, slot):
            N8.forward(self, x, slot)
            row = self.bufs["c0"][slot // 2, slot % 2]
            if self.far:
                row += 0.5
            if self.bump:
                row.view(torch.int16)[0] += 1            # one bf16 code on entry 0
            return x

    for bump, far, ok in ((False, False, True), (True, False, True), (False, True, False)):
        bufs = {n: torch.zeros(4, 2, 8, dtype=torch.bfloat16) for n in ("c0", "c1")}
        layer = C8(bufs)
        layer.bump, layer.far = bump, far
        x = torch.linspace(1.0, 2.0, 8)
        for n in bufs:                                    # the seeded capture: slot 1 already holds the native write
            bufs[n][0, 1] = x.to(torch.bfloat16)
        env = types.SimpleNamespace(layer=layer, fresh_kv=None, caches=[types.SimpleNamespace(
            name=n, block_size=2, uses_slot_mapping=True, geom={}, tokens_per_entry=1) for n in bufs])
        cases = types.SimpleNamespace(_C=types.SimpleNamespace(env=env, sigs=None),
                                      call=lambda args: env.layer.forward(*args[0]),
                                      kv_written=lambda args: {n: b[1].float().clone() for n, b in args[2].bufs.items()},
                                      kv_format=lambda: {"c0": "bf16", "c1": "bf16"})
        kv = types.SimpleNamespace(bufs={n: (b, b) for n, b in bufs.items()},
                                   tables={n: torch.tensor([[0, 1, 2, 3]]) for n in bufs},
                                   slots={n: torch.tensor([1]) for n in bufs}, seq_lens=torch.tensor([2]), q=1)
        case = {"args": ((x, 1), {}, kv), "src": None,
                "mwin": {n: [{"seq_len": 2, "first_block": 0, "n": 1}] for n in bufs}}
        nat = pb.NativeWrites(cases, _kut_rank_exec(), None, f"{N8.__module__}:{N8.__qualname__}")
        res = pb.probe_call(cases, PROBE, case, None, None, nat=nat)["kv"]["native"]
        assert res["error"] is None, res
        assert res["caches"]["c0"]["written"] == 8 and res["caches"]["c1"]["written"] == 8, res
        assert res["caches"]["c0"]["ok"] is ok and res["caches"]["c1"]["ok"], (bump, far, res)
