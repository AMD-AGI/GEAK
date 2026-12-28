"""MKTV-1: vLLM target_verify probe sequences (examples/probe_sequences/probe_seq_vllm_tv.py) on the REAL tv1 shim.

The rig builds the proven vLLM hooks package (tools/vendor_hooks.py --proven: cases_vllm.py, fw_vllm_tv.py,
mt_cases.py, layer_capture.py, probe_seq.py ...) and the shim's own classes (``fw_vllm_tv.classes_for``) over fake
vLLM-free bases: only the metadata build (vLLM's CommonAttentionMetadata / builders) is replaced; every layout, slot,
plan, advance and fresh-seeding method is the shim's / cases_vllm's code. The synthetic reference is T26-shaped (MT
mk_cases index, decode + target_verify, Q 4, a mixed-context verify case; per-cache: a bf16 and a uint8 cache).

Expected rows / positions / windows / slots are computed here independently (the plan arithmetic written out), not
read back from the code under test. Without the port the same harness is refused (probe_seq: NotImplementedError).
"""
import copy
import importlib.util
import os
import shutil
import sys
import types

import pytest

import example_hooks

torch = pytest.importorskip("torch")

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = os.path.join(LAYER, "examples", "probe_sequences", "probe_seq_vllm_tv.py")
BS = 16
Q = 4
STEPS = 4
N_SINGLE = 2
CACHES = {"attn": ([BS, 8], torch.bfloat16), "idx": ([BS, 4], torch.uint8)}
SINGLE = ([BS, 8], torch.bfloat16)
META = {"layer_harness": "cases_vllm_mt", "tp": 2,
        "mt": {"schema": "mk.mt/1", "phases": ["decode", "target_verify"], "ctx_mix": [[40, 72]],
               "verify": {"q_per_req": Q, "algorithm": "mtp", "topk": 1, "ragged": "static", "num_reqs": [1, 2],
                          "ctx_mix": [[40, 72]]}},
        "vllm_tv": {"schema": "mk.vllm_tv/1", "generation": "tv1", "version": "1"}}
# (sig, phase, ctx_list) of the synthetic reference, 6 captured steps each (T26's grid, smaller contexts)
CASES = (("w1_ctx40", "decode", [40]), ("w2_ctx72_mix", "decode", [40, 72]),
         ("tv_r1q4_ctx40", "target_verify", [40]), ("tv_r2q4_ctx72_mix", "target_verify", [40, 72]))
N_CAPTURED = 6


@pytest.fixture
def clean_modules():
    before = dict(sys.modules)
    yield
    for k in set(sys.modules) - set(before):
        sys.modules.pop(k, None)
    sys.modules.update(before)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _pages(n, shape, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    if dtype == torch.uint8:
        return torch.randint(0, 255, [n] + list(shape), generator=g, dtype=torch.uint8)
    return torch.randn([n] + list(shape), generator=g).to(dtype)


def _windows(lens, shape, dtype, seed):
    return [{"seq_len": int(L), "first_block": 0, "pages": _pages((int(L) - 1) // BS + 1, shape, dtype, seed + j)}
            for j, L in enumerate(lens)]


def _step(lens, q, multi, seed, verify, window=None):
    prefix = [L - q for L in lens]
    pos = [p + j for p in prefix for j in range(q)]
    T = len(pos)
    g = torch.Generator().manual_seed(1000 + seed)
    args = [torch.tensor(pos, dtype=torch.int64), torch.randn(T, 8, generator=g).to(torch.bfloat16)]
    if multi:
        ex = {"kv_caches": [{"key": n, "layer_name": n, "block_size": BS, "tokens_per_entry": 1,
                             "kv_window": _windows(lens, sh, dt, seed * 10 + i)}
                            for i, (n, (sh, dt)) in enumerate(CACHES.items())],
              "seq_lens": torch.tensor(lens, dtype=torch.int32)}
    else:
        ex = {"kv_window": _windows(lens, SINGLE[0], SINGLE[1], seed * 10), "block_size": BS, "kv_block_dim": 0,
              "layer_name": "attn", "slot_mapping": torch.tensor([L - 1 for L in lens], dtype=torch.int64)}
        if window:
            ex["window"] = int(window) + q - 1          # the generator widens a verify step's window to W + Q - 1
    if verify:
        ex["verify"] = {"schema": "mk.vllm_tv.verify/1", "seq_lens_semantics": "prefix_plus_q", "q_per_req": q,
                        "draft_token_num": q, "prefix_lens": prefix, "positions": pos,
                        "positions_arg": {"name": "positions", "index": 0}, "out_cache_loc_rows": T,
                        # the batch fields T26's capture records too (t26b_ref_summary.txt)
                        "query_start_loc": [i * q for i in range(len(prefix) + 1)], "max_query_len": q,
                        "num_actual_tokens": T}
    return {"args": args, "kwargs": {}, "extra": ex}


def _ref(multi, window=None):
    steps, mk = [], []
    for c, (sig, phase, ctx) in enumerate(CASES):
        q = Q if phase == "target_verify" else 1
        first = len(steps)
        for t in range(N_CAPTURED):
            lens = [x + (t + 1) * q for x in ctx]
            steps.append(_step(lens, q, multi, 7 * c + t, phase == "target_verify",
                               window if phase == "target_verify" else None))
        mk.append({"sig": sig, "phase": phase, "R": len(ctx), "Q": q, "T": len(ctx) * q, "ctx_list": ctx,
                   "first_step": first, "steps": N_CAPTURED})
    return {"steps": steps, "mk_cases": mk}


class Rig:
    """The proven hooks package + the shim's TV classes over vLLM-free bases."""

    def __init__(self, tmp_path, multi, window=None, ref=None):
        hooks = tmp_path / "hooks"
        example_hooks.copy("vllm", hooks, proven=True)
        shutil.copy(PORT, hooks / "probe_seq_vllm_tv.py")
        self.dir = str(hooks)
        cv = _load("_t_mktv_cv", os.path.join(self.dir, "cases_vllm.py"))
        mt = _load("_t_mktv_mt", os.path.join(self.dir, "mt_cases.py"))
        lc = _load("_t_mktv_lc", os.path.join(self.dir, "layer_capture.py"))
        fvtv = _load("_vtv_fw_vllm_tv", os.path.join(self.dir, "fw_vllm_tv.py"))
        self.cv, self.fvtv = cv, fvtv
        L = cv.LayerEnv

        class BaseEnv:
            device = "cpu"
            planned_kv = False
            run_kv, fresh_multi_kv, _tables, _multi = L.run_kv, L.fresh_multi_kv, L._tables, L._multi
            cache_records, decode_kv, fresh_kv = L.cache_records, L.decode_kv, L.fresh_kv

            def __init__(self, ref, caches):
                self.ref, self.caches, self.lc = ref, caches, lc

            def metadata(self, seq_lens, bt, slots):
                return {"fake_decode_md": True}

            def _alloc(self, c, n_blocks):
                t = torch.zeros([int(n_blocks)] + list(c.page_shape), dtype=c.page_dtype)
                return t, t

            def build_metadata(self, kv, graph=False):
                return {"fake_decode_md": True}

        class BaseCases:
            io = None
            seq_steps, min_seq_steps, fresh_steps = N_CAPTURED, 2, 0

            def __init__(self, env, per_cache):
                self.env, self.steps, self._per_cache = env, env.ref["steps"], per_cache
                self._mt_cache = None

            def _dev(self, x):
                return x

            def sigs(self):
                return [(e["sig"], e["R"], max(e["ctx_list"]), list(range(e["first_step"],
                                                                         e["first_step"] + e["steps"])))
                        for e in self.env.ref["mk_cases"]]

            def case_of(self, sig):
                for e in self.env.ref["mk_cases"]:
                    if e["sig"] == sig:
                        return dict(e)
                raise KeyError(sig)

            kv, args, random_args = cv.DecoderCases.kv, cv.DecoderCases.args, cv.DecoderCases.random_args

        cv._mk_vtv_bases = (BaseEnv, BaseCases)
        cvmt = types.SimpleNamespace(cv=cv, mt=mt, _D=self.dir, MTDecoderCases=None, __name__="_t_mktv_cvmt",
                                     __file__=os.path.join(self.dir, "cases_vllm_mt.py"))
        TVEnv, TVCases = fvtv.classes_for(cvmt)

        class Env(TVEnv):
            builds = 0

            def build_metadata(self, kv, graph=False):      # vLLM's builders are not on the CPU host
                type(self).builds += 1
                return {"fake_verify_md": True}

        class Cases(TVCases):
            pass

        Cases.__module__ = cv.__name__                       # probe_seq._cases_vllm_of finds cases_vllm by it
        caches = None
        if multi:
            caches = [types.SimpleNamespace(name=n, block_size=BS, uses_slot_mapping=True, geom={"block_size": BS},
                                            page_shape=list(sh), page_dtype=dt, spec=None, module=None)
                      for n, (sh, dt) in CACHES.items()]
        self.ref = ref if ref is not None else _ref(multi, window)
        self.env = Env(self.ref, caches)
        self.C = Cases(self.env, multi)
        self.cases = types.SimpleNamespace(_C=self.C)
        self.tv = _load("_t_mktv_probe_seq_vllm_tv", os.path.join(self.dir, "probe_seq_vllm_tv.py"))
        self.multi = multi

    def build(self, meta=META, steps=STEPS, n_single=N_SINGLE):
        return self.tv.build_sequences(self.cases, None, copy.deepcopy(meta), steps, n_single)

    def old_probe_seq(self):
        return _load("_t_mktv_old_ps", os.path.join(self.dir, "probe_seq.py"))


def _ints(t):
    return [int(x) for x in t.reshape(-1).tolist()]


def _first_idx(sig):
    i = [c[0] for c in CASES].index(sig)
    return i * N_CAPTURED


def _verify_steps():
    return {_first_idx(s) + t for s, ph, _ in CASES if ph == "target_verify" for t in range(N_CAPTURED)}


# -- without the port ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("multi", [True, False])
def test_without_port_the_tv1_harness_is_refused(tmp_path, clean_modules, multi):
    """probe_seq (OLD's builders) has no vLLM verify builder: the same harness is a NotImplementedError (Module B
    blocks the phase -- decode included, the build is all-or-nothing)."""
    rig = Rig(tmp_path, multi)
    ps = rig.old_probe_seq()
    with pytest.raises(NotImplementedError, match="SGLang MT harness only"):
        ps.build_sequences(rig.cases, None, copy.deepcopy(META), STEPS, N_SINGLE)


# -- per-cache layer (T26: MLA cache + indexer K cache) ----------------------------------------------------------------

def test_multi_all_sequences_and_lengths(tmp_path, clean_modules):
    out = Rig(tmp_path, True).build()
    assert {k: len(v) for k, v in out.items()} == {"single": 2, "cached": 4, "fresh": 4,
                                                  "tv_single": 2, "tv_cached": 4, "tv_fresh": 4}


def test_multi_decode_sequences_take_decode_steps_only(tmp_path, clean_modules):
    rig = Rig(tmp_path, True)
    out = rig.build()
    vs = _verify_steps()
    for k in ("single", "cached", "fresh"):
        assert all(c["src"] not in vs for c in out[k]), k
        for c in out[k]:
            kv = c["args"][2]
            assert int(getattr(kv, "q", 1) or 1) == 1 and type(kv).__name__ == "MultiKV", k
    assert "_tv_decode_only" not in rig.C.__dict__          # the harness switch is restored


@pytest.mark.parametrize("multi", [True, False])
def test_decode_sequences_never_take_verify_cases_listed_first(tmp_path, clean_modules, multi):
    """mk_cases with the verify cases FIRST: without the harness's decode-only switch OLD's decode builder would take
    a verify case for single / cached / fresh; with it, only decode steps (and the same verify sequences)."""
    ref = _ref(multi)
    ref["mk_cases"] = [e for e in ref["mk_cases"] if e["phase"] != "decode"] + \
        [e for e in ref["mk_cases"] if e["phase"] == "decode"]
    out = Rig(tmp_path, multi, ref=ref).build()
    vs = _verify_steps()
    for k in ("single", "cached", "fresh"):
        assert out[k] and all(c["src"] not in vs for c in out[k]), k
        assert all(int(getattr(c["args"][2], "q", 1) or 1) == 1 for c in out[k]), k
    assert [c["sig"] for c in out["single"]] == ["w1_ctx40", "w2_ctx72_mix"]
    assert len(out["tv_fresh"]) == STEPS and all(c["src"] in vs for c in out["tv_cached"])


def test_multi_tv_fresh_rows_positions_seq_lens_windows_slots(tmp_path, clean_modules):
    """tv_fresh: R=2 requests at fresh_offsets(q=Q) of the mixed verify case ([40, 72] -> d = [0, 17]); step t at
    prefix d + (t-1)Q, seq_lens prefix + Q, positions P + arange(Q), R x Q slots on ONE fresh layout (n_max 33 ->
    3 blocks a request after the null block), the positions arg rewritten, windows the blocks up to seq_len."""
    rig = Rig(tmp_path, True)
    out = rig.build()
    d = [0, 17]
    bps = (max(d) + STEPS * Q - 1) // BS + 1
    assert bps == 3
    bufs0 = None
    src = _first_idx("tv_r2q4_ctx72_mix")
    for t, c in enumerate(out["tv_fresh"], 1):
        a, kw, kv = c["args"]
        pre = [x + (t - 1) * Q for x in d]
        pos = [p + j for p in pre for j in range(Q)]
        assert c["src"] == src and c["window"] is None
        assert _ints(a[0]) == pos and a[0].dtype == torch.int64          # the positions arg (positions_arg index 0)
        assert a[1].shape == (2 * Q, 8) and a[1].dtype == torch.bfloat16
        assert kv.q == Q and list(kv.prefix) == pre and _ints(kv.seq_lens) == [p + Q for p in pre]
        assert _ints(kv.positions) == pos and kv.num_tokens == 2 * Q
        for name in CACHES:
            want = [(1 + i * bps + p // BS) * BS + p % BS for i in range(2) for p in pos[i * Q:(i + 1) * Q]]
            assert _ints(kv.slots[name]) == want, (t, name)
            assert c["mwin"][name] == [{"seq_len": L, "first_block": 0, "n": (L - 1) // BS + 1}
                                       for L in _ints(kv.seq_lens)]
        b = {n: kv.bufs[n][1] for n in CACHES}
        bufs0 = bufs0 or b
        assert all(b[n] is bufs0[n] for n in CACHES)                    # one state for the whole sequence
    seqs = [_ints(c["args"][2].seq_lens) for c in out["tv_fresh"]]
    assert all([y - x for x, y in zip(a_, b_)] == [Q, Q] for a_, b_ in zip(seqs, seqs[1:]))   # KV advances by Q


def test_multi_tv_fresh_reads_its_own_writes(tmp_path, clean_modules):
    """Step t+1 reads what step t wrote: a write at step t's slots is visible through step t+1's table at those
    positions (the probe's J-P6 dependence: no re-seed between steps)."""
    out = Rig(tmp_path, True).build()
    k1, k2 = out["tv_fresh"][0]["args"][2], out["tv_fresh"][1]["args"][2]
    for name in CACHES:
        bound = k1.bufs[name][1]
        for s in _ints(k1.slots[name]):
            bound[s // BS, s % BS].fill_(7)
        tab = k2.tables[name]
        for i in range(2):
            for p in list(k1.positions[i * Q:(i + 1) * Q]):
                p = int(p)
                blk = int(tab[i, p // BS])
                assert int(k2.bufs[name][1][blk, p % BS].reshape(-1)[0].float()) == 7, (name, i, p)


def test_multi_tv_cached_follows_capture_plus_q(tmp_path, clean_modules):
    """tv_cached: 4 consecutive captured steps of the mixed verify case (+Q per request) on ONE run plan seeded from
    the first step (plan_run: null block 0, request 0 blocks 0..3 at base 1, request 1 blocks 0..5 at base 5)."""
    rig = Rig(tmp_path, True)
    out = rig.build()
    first = _first_idx("tv_r2q4_ctx72_mix")
    base = [1, 5]
    bufs0 = None
    for j, c in enumerate(out["tv_cached"]):
        a, kw, kv = c["args"]
        assert c["src"] == first + j
        pre = [40 + j * Q, 72 + j * Q]
        pos = [p + i for p in pre for i in range(Q)]
        assert list(kv.prefix) == pre and _ints(kv.seq_lens) == [p + Q for p in pre] and _ints(kv.positions) == pos
        assert _ints(a[0]) == pos                                        # captured positions, unchanged args
        for name in CACHES:
            want = [(base[i] + p // BS) * BS + p % BS for i in range(2) for p in pos[i * Q:(i + 1) * Q]]
            assert _ints(kv.slots[name]) == want, (j, name)
            cap = rig.ref["steps"][first + j]["extra"]["kv_caches"][list(CACHES).index(name)]["kv_window"]
            assert c["mwin"][name] == [{"seq_len": w["seq_len"], "first_block": 0, "n": w["pages"].shape[0]}
                                       for w in cap]
        b = {n: kv.bufs[n][1] for n in CACHES}
        bufs0 = bufs0 or b
        assert all(b[n] is bufs0[n] for n in CACHES)


def test_multi_tv_single_on_the_captured_batch(tmp_path, clean_modules):
    rig = Rig(tmp_path, True)
    out = rig.build()
    assert [c["sig"] for c in out["tv_single"]] == ["tv_r1q4_ctx40", "tv_r2q4_ctx72_mix"]
    for c in out["tv_single"]:
        kv = c["args"][2]
        st = rig.ref["steps"][c["src"]]
        assert _ints(kv.seq_lens) == _ints(st["extra"]["seq_lens"]) and kv.q == Q
        assert _ints(kv.positions) == st["extra"]["verify"]["positions"] == _ints(c["args"][0][0])
        assert all(len(_ints(kv.slots[n])) == kv.num_tokens == len(kv.prefix) * Q for n in CACHES)


# -- single-cache layer -------------------------------------------------------------------------------------------------

def test_single_cache_tv_sequences(tmp_path, clean_modules):
    """Single cache (VerifyKV): fresh rows at base j * bps (fresh_verify_kv: no null block), cached rows of
    verify_run_kv (compact_blocks of the first step extended by (n-1)Q: bases 0 and 4); windows from the kv's own
    rows (base, first block, the blocks up to seq_len)."""
    rig = Rig(tmp_path, False)
    out = rig.build()
    assert {k: len(v) for k, v in out.items()} == {"single": 2, "cached": 4, "fresh": 4,
                                                  "tv_single": 2, "tv_cached": 4, "tv_fresh": 4}
    d, bps = [0, 17], 3
    for t, c in enumerate(out["tv_fresh"], 1):
        a, kw, kv = c["args"]
        pre = [x + (t - 1) * Q for x in d]
        pos = [p + j for p in pre for j in range(Q)]
        assert _ints(a[0]) == pos and _ints(kv.positions) == pos and _ints(kv.seq_lens) == [p + Q for p in pre]
        assert _ints(kv.slots) == [(i * bps + p // BS) * BS + p % BS for i in range(2) for p in pos[i * Q:(i + 1) * Q]]
        assert c["window"] == [{"seq_len": p + Q, "first_block": 0, "base": i * bps, "n": (p + Q - 1) // BS + 1}
                               for i, p in enumerate(pre)]
        assert kv.cache is out["tv_fresh"][0]["args"][2].cache
    for j, c in enumerate(out["tv_cached"]):
        kv = c["args"][2]
        pre = [40 + j * Q, 72 + j * Q]
        pos = [p + i for p in pre for i in range(Q)]
        assert _ints(kv.slots) == [([0, 4][i] + p // BS) * BS + p % BS for i in range(2) for p in pos[i * Q:(i + 1) * Q]]
        assert c["window"] == [{"seq_len": p + Q, "first_block": 0, "base": [0, 4][i], "n": (p + Q - 1) // BS + 1}
                               for i, p in enumerate(pre)]
        assert kv.cache is out["tv_cached"][0]["args"][2].cache
    vs = _verify_steps()
    assert all(c["src"] not in vs for k in ("single", "cached", "fresh") for c in out[k])


def test_single_cache_window_bounds_fresh_offsets(tmp_path, clean_modules):
    """A windowed cache: the TRUE window W (recorded W + Q - 1, fw_vllm_tv.true_windows) caps the offsets so the
    fresh rows never slide: W 30, 4 steps of Q 4 -> d_j + 16 <= 29 -> stride 13 (not 17)."""
    out = Rig(tmp_path, False, window=30).build()
    d = [int(x) for x in out["tv_fresh"][0]["args"][2].prefix]
    assert d == [0, 13]
    assert max(int(x) for x in out["tv_fresh"][-1]["args"][2].seq_lens) <= 30 - 1


# -- fail closed ------------------------------------------------------------------------------------------------------

def test_wrong_q_in_a_captured_step_is_refused(tmp_path, clean_modules):
    rig = Rig(tmp_path, True)
    rig.ref["steps"][_first_idx("tv_r1q4_ctx40") + 2]["extra"]["verify"]["q_per_req"] = 3
    with pytest.raises(RuntimeError, match="not Q=4 verify steps"):
        rig.build()


def test_meta_q_disagreeing_with_the_cases_is_refused(tmp_path, clean_modules):
    meta = copy.deepcopy(META)
    meta["mt"]["verify"]["q_per_req"] = 5
    with pytest.raises(RuntimeError, match="not Q=5"):
        Rig(tmp_path, True).build(meta=meta)


def test_a_reseeded_step_is_refused(tmp_path, clean_modules):
    """An env whose advance hands back a NEW cache (the harness's own UT fresh run does that) is refused: the probe's
    step would not read the kernel's earlier writes."""
    rig = Rig(tmp_path, False)
    adv = type(rig.env).advance

    def advance(self, kv, k):
        out = adv(self, kv, k)
        out.cache = out.cache.clone()
        return out
    type(rig.env).advance = advance
    with pytest.raises(RuntimeError, match="not on step 0's KV buffers"):
        rig.build()


def test_wrong_slots_are_refused(tmp_path, clean_modules):
    rig = Rig(tmp_path, True)
    vt = type(rig.env)._verify_tables

    def bad(self, c, rows, scratch, n_logical, seq_lens, q):
        bt, sl = vt(self, c, rows, scratch, n_logical, seq_lens, q)
        return bt, sl + 1
    type(rig.env)._verify_tables = bad
    with pytest.raises(RuntimeError, match="not the tokens' positions"):
        rig.build()


def test_kv_not_advancing_by_q_is_refused(tmp_path, clean_modules):
    """A verify batch whose seq_lens are not prefix + Q / whose positions are not P + arange(Q) is refused."""
    rig = Rig(tmp_path, False)
    adv = type(rig.env).advance

    def advance(self, kv, k):
        return adv(self, kv, k + 1)                 # skips a step: +2Q
    type(rig.env).advance = advance
    with pytest.raises(RuntimeError, match="is not R=2 requests x Q=4"):
        rig.build()


def test_state_cache_is_refused(tmp_path, clean_modules):
    rig = Rig(tmp_path, True)
    rig.env.caches[1].geom["state"] = True
    with pytest.raises(NotImplementedError, match="state"):
        rig.build()


def test_tv1_not_declared_or_env_incomplete_is_refused(tmp_path, clean_modules):
    rig = Rig(tmp_path, True)
    meta = copy.deepcopy(META)
    meta.pop("vllm_tv")
    with pytest.raises(NotImplementedError, match="verify generation tv1"):
        rig.build(meta=meta)
    rig2 = Rig(tmp_path / "b", True)
    type(rig2.env).verify_run_kv = None
    with pytest.raises(NotImplementedError, match="verify_run_kv"):
        rig2.build()


def test_decode_only_task_goes_to_probe_seq_unchanged(tmp_path, clean_modules):
    """No target_verify: probe_seq.build_sequences itself (same sequences as calling it directly)."""
    meta = copy.deepcopy(META)
    meta["mt"]["phases"] = ["decode"]
    rig = Rig(tmp_path, True)
    ref = {k: v for k, v in rig.ref.items()}
    ref["mk_cases"] = [e for e in ref["mk_cases"] if e["phase"] == "decode"]
    rig.env.ref = ref
    got = rig.build(meta=meta)
    want = rig.old_probe_seq().build_sequences(rig.cases, None, copy.deepcopy(meta), STEPS, N_SINGLE)
    assert sorted(got) == sorted(want) == ["cached", "fresh", "single"]
    for k in got:
        assert [c["src"] for c in got[k]] == [c["src"] for c in want[k]]
        assert [_ints(c["args"][2].seq_lens) for c in got[k]] == [_ints(c["args"][2].seq_lens) for c in want[k]]


def test_probe_sequences_for_phases_and_rebuild(tmp_path, clean_modules):
    """The hook entry: decode kinds and tv_* kinds of one build; a repeated (phase, kind) rebuilds on new caches."""
    rig = Rig(tmp_path, True)
    env = types.SimpleNamespace(h=None, meta=copy.deepcopy(META), steps=STEPS, n_single=N_SINGLE)
    f = rig.tv.probe_sequences_for
    a = f(rig.cases, env, "fresh", "target_verify", STEPS)
    assert len(a) == STEPS and all(c["args"][2].q == Q for c in a)
    assert len(f(rig.cases, env, "fresh", "decode", STEPS)) == STEPS
    b = f(rig.cases, env, "fresh", "target_verify", STEPS)
    assert b[0]["args"][2].bufs["attn"][1] is not a[0]["args"][2].bufs["attn"][1]


# -- review fixes (MKTV review 1.1, 1.4): verify-only tasks; the judge's own consumers on the produced cases ---------

@pytest.mark.parametrize("multi", [True, False])
def test_verify_only_task_builds_tv_sequences_only(tmp_path, clean_modules, multi):
    """meta.mt.phases [target_verify] (mt_cases allows it): no decode sequences, the tv_* ones built (was IndexError)."""
    ref = _ref(multi)
    ref["mk_cases"] = [e for e in ref["mk_cases"] if e["phase"] == "target_verify"]
    meta = copy.deepcopy(META)
    meta["mt"]["phases"] = ["target_verify"]
    out = Rig(tmp_path, multi, ref=ref).build(meta=meta)
    assert {k: len(v) for k, v in out.items()} == {"single": 0, "cached": 0, "fresh": 0,
                                                  "tv_single": 2, "tv_cached": 4, "tv_fresh": 4}


REPO = os.path.abspath(os.path.join(LAYER, "..", "..", "..", "..", ".."))
JUDGE_PROBE = os.path.join(REPO, "kernel_workflow", "layer_author", "judge", "probe.py")


class _Sink:
    def begin(self):
        pass

    def take(self):
        return {"ports": {}, "info": {}, "error": 0, "sites": {}}


def _writing_cases(rig):
    """cases.call: a stand-in layer that writes 1 into every slot of the call (every cache), like a kernel does."""
    def call(args):
        kv = args[2]
        if isinstance(getattr(kv, "bufs", None), dict):
            for name, (_, bound) in kv.bufs.items():
                for s in _ints(kv.slots[name]):
                    bound[s // BS, s % BS] = 1
        else:
            for s in _ints(kv.slots):
                kv.cache[s // BS, s % BS] = 1
    return types.SimpleNamespace(_C=rig.C, call=call)


@pytest.mark.skipif(not os.path.isfile(JUDGE_PROBE), reason="layer_author judge not in this checkout")
@pytest.mark.parametrize("multi", [True, False])
def test_judge_probe_call_on_the_produced_verify_cases(tmp_path, clean_modules, multi):
    """Module B's probe_call / _extra on every tv_* case: only the current tokens' blocks change, every slot is seen
    written, the recorded seq_lens / reference extra seq_lens are prefix + Q (prefix_plus_q), the window pages are the
    blocks up to seq_len."""
    pb = _load("_t_mktv_judge_probe", JUDGE_PROBE)
    rig = Rig(tmp_path, multi)
    out = rig.build()
    cases = _writing_cases(rig)
    for name in ("tv_single", "tv_cached", "tv_fresh"):
        for c in out[name]:
            kv = c["args"][2]
            pre = [int(p) for p in kv.prefix]
            rec = pb.probe_call(cases, _Sink(), c, bs_default=BS)
            assert rec["exception"] is None
            k = rec["kv"]
            if multi:
                assert k["multi"] and k["seq_lens"] == [p + Q for p in pre]
                for n, cc in k["caches"].items():
                    assert cc["outside_changed"] == 0 and all(cc["slot_changed"]), (name, n)
                    assert [p.shape[0] for p in cc["pre"]] == [(p + Q - 1) // BS + 1 for p in pre]
            else:
                assert k["outside_changed"] == 0 and all(k["slot_changed"]) and k["seq_lens"] == [p + Q for p in pre]
                assert [p.shape[0] for p in k["pre"]] == [(p + Q - 1) // BS + 1 for p in pre]
            ex = pb._extra(types.SimpleNamespace(extra=lambda r, i: rig.ref["steps"][i]["extra"]), rec, 0)
            assert _ints(ex["seq_lens"]) == [p + Q for p in pre], name


@pytest.mark.skipif(not os.path.isfile(JUDGE_PROBE), reason="layer_author judge not in this checkout")
@pytest.mark.parametrize("name", ["tv_single", "tv_cached", "tv_fresh"])
def test_judge_j2_single_cache_verify_record_maps_rows_to_requests(tmp_path, clean_modules, name):
    """MKTV-4 J2 fixed (MKDRAFT2): the judge's single-cache record of a vLLM verify call carries ``slot_seq`` (row ->
    request, Q rows per request, request-major) and ``slot_pos`` (row -> absolute position P_r + t), so chain_seq puts
    the chain's KV writes of row j into request j // Q's window. It does NOT carry ``q_per_req`` (that switches
    ``_extra`` to the SGLang verify record, seq_lens = prefixes): the reference extra's seq_lens stay P + Q."""
    pb = _load("_t_mktv_judge_probe2", JUDGE_PROBE)
    rig = Rig(tmp_path, False)
    for c in rig.build()[name]:
        kv = c["args"][2]
        pre = [int(p) for p in kv.prefix]
        rec = pb.probe_call(_writing_cases(rig), _Sink(), c, bs_default=BS)
        k = rec["kv"]
        assert k["slot_seq"] == [r for r in range(len(pre)) for _ in range(Q)], name
        assert k["slot_pos"] == [p + t for p in pre for t in range(Q)], name
        assert pb._slot_seq(k) == k["slot_seq"] and "q_per_req" not in k
        assert pb._slot_name(k, Q) == f"token {Q} (sequence {1 if len(pre) > 1 else 0}, position {k['slot_pos'][Q]})" \
            if len(pre) > 1 else True
        ex = pb._extra(types.SimpleNamespace(extra=lambda r, i: rig.ref["steps"][i]["extra"]), rec, 0)
        assert _ints(ex["seq_lens"]) == [p + Q for p in pre], name


@pytest.mark.skipif(not os.path.isfile(JUDGE_PROBE), reason="layer_author judge not in this checkout")
@pytest.mark.parametrize("multi", [True, False])
def test_judge_j1_reference_extra_verify_is_the_calls(tmp_path, clean_modules, multi):
    """MKTV-4 J1 fixed (MKDRAFT2): the reference ``extra.verify`` of a vLLM verify call is THIS call's batch
    (prefix_lens, positions, query_start_loc, out_cache_loc_rows, num_actual_tokens), not the source step's: tv_fresh
    runs another batch than the step it was built from. The captured semantics (prefix_plus_q) and the other keys stay;
    seq_lens stay P + Q. On tv_single (a replay of the source step) the result equals the source's own fields."""
    pb = _load("_t_mktv_judge_probe3", JUDGE_PROBE)
    rig = Rig(tmp_path, multi)
    out = rig.build()
    S = types.SimpleNamespace(extra=lambda r, i: rig.ref["steps"][i]["extra"])
    stale = 0
    for name in ("tv_single", "tv_cached", "tv_fresh"):
        for c in out[name]:
            kv = c["args"][2]
            pre = [int(p) for p in kv.prefix]
            R = len(pre)
            pos = [p + t for p in pre for t in range(Q)]
            rec = pb.probe_call(_writing_cases(rig), _Sink(), c, bs_default=BS)
            src = rig.ref["steps"][c["src"]]["extra"]["verify"]
            ex = pb._extra(S, rec, 0)
            v = ex["verify"]
            stale += src["positions"] != pos
            assert v["prefix_lens"] == pre and v["positions"] == pos, name
            assert v["out_cache_loc_rows"] == R * Q and v["num_actual_tokens"] == R * Q, name
            assert v["query_start_loc"] == [i * Q for i in range(R + 1)] and v["max_query_len"] == Q, name
            assert v["seq_lens_semantics"] == "prefix_plus_q" and v["schema"] == src["schema"], name
            assert v["positions_arg"] == src["positions_arg"] and v["q_per_req"] == Q, name
            assert _ints(ex["seq_lens"]) == [p + Q for p in pre], name
            if name == "tv_single":
                assert v["positions"] == src["positions"] and v["prefix_lens"] == src["prefix_lens"]
            # the source step's record is never mutated
            assert rig.ref["steps"][c["src"]]["extra"]["verify"] is src
    assert stale > 0          # the fresh batches really differ from their source steps (the test can fail)


@pytest.mark.skipif(not os.path.isfile(JUDGE_PROBE), reason="layer_author judge not in this checkout")
@pytest.mark.parametrize("multi", [True, False])
def test_judge_j1_j2_leave_decode_records_unchanged(tmp_path, clean_modules, multi):
    """A decode call (Q 1) of the same harness: no slot_seq / slot_pos / verify_call in its record and no verify
    section in its reference extra (decode records are as before the J1 / J2 fix)."""
    pb = _load("_t_mktv_judge_probe4", JUDGE_PROBE)
    rig = Rig(tmp_path, multi)
    out = rig.build()
    S = types.SimpleNamespace(extra=lambda r, i: rig.ref["steps"][i]["extra"])
    n = 0
    for name in ("single", "cached", "fresh"):
        for c in out.get(name) or []:
            rec = pb.probe_call(_writing_cases(rig), _Sink(), c, bs_default=BS)
            k = rec["kv"]
            if k is None:
                continue
            n += 1
            assert not ({"slot_seq", "slot_pos", "verify_call", "q_per_req"} & set(k)), name
            assert "verify" not in pb._extra(S, rec, 0), name
    assert n > 0


@pytest.mark.skipif(not os.path.isfile(JUDGE_PROBE), reason="layer_author judge not in this checkout")
def test_judge_j2_slot_count_mismatch_fails_the_call(tmp_path, clean_modules):
    """MKDRAFT2 review m5: a single-cache verify call whose written rows are not R x Q is a failed call (recorded on
    the call record), not an exception that aborts the probe run, and gets no slot_seq."""
    pb = _load("_t_mktv_judge_probe5", JUDGE_PROBE)
    rig = Rig(tmp_path, False)
    c = rig.build()["tv_fresh"][0]
    kv = c["args"][2]
    kv.slots = kv.slots.reshape(-1)[:-1]
    rec = pb.probe_call(_writing_cases(rig), _Sink(), c, bs_default=BS)
    assert "verify call:" in (rec["exception"] or "") and "slot_seq" not in rec["kv"]
