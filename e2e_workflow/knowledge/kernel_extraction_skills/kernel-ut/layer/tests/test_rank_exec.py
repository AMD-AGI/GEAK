"""judge/rank_exec.py (judge_specs §4), CPU only: correctness body (direct and through _Rank with a fake hook
module), RefBook, KV-write judges, draw picker, integrity / lease refusals, output line format, run_ranks."""
import argparse
import concurrent.futures
import importlib.util
import io
import json
import os
import re
import shutil
import sys
import textwrap
from contextlib import redirect_stdout

import pytest

TESTS = os.path.dirname(os.path.abspath(__file__))
JUDGE = os.path.join(os.path.dirname(TESTS), "judge")
RUNTIME = ("harness_lib.py", "leg_runner.py", "overlay_setup.py", "rank_exec.py", "compare.py", "synth_ref.py",
           "integrity.py", "CONSTANTS.json")


def _load(path, alias):
    saved = list(sys.path)       # rank_exec drops its own dir from sys.path (OLD guard): keep the session's
    try:
        spec = importlib.util.spec_from_file_location(alias, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[alias] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path[:] = saved


@pytest.fixture(scope="module")
def torch():
    try:
        import torch as t
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"torch unavailable: {exc}")
    return t


@pytest.fixture()
def rx():
    return _load(os.path.join(JUDGE, "rank_exec.py"), f"_t_rx_{os.urandom(4).hex()}")


@pytest.fixture()
def h():
    return _load(os.path.join(JUDGE, "harness_lib.py"), f"_t_rx_hl_{os.urandom(4).hex()}")


def _task(tmp_path, meta, hooks_src=None, name="task"):
    task = tmp_path / name
    (task / "mk_ut").mkdir(parents=True)
    for f in RUNTIME:
        shutil.copy2(os.path.join(JUDGE, f), task / "mk_ut" / f)
    (task / "mk_ut" / "__init__.py").write_text("")
    if hooks_src is not None:
        (task / "layer_hooks.py").write_text(textwrap.dedent(hooks_src))
    (task / "meta.json").write_text(json.dumps(meta))
    return str(task)


# ---------------------------------------------------------------------------------------------------------
# a fake hook module: y = x * w (+ a per-leg perturbation chosen by env), fresh outputs
# ---------------------------------------------------------------------------------------------------------

HOOKS = """
import os
import torch

W = None
BUG = os.environ.get("MK_TEST_BUG", "")
SHARED = None


def setup(h, meta, rank, world):
    global W
    W = torch.linspace(0.5, 1.5, 8)


def teardown():
    pass


def call(args):
    global SHARED
    y = args["x"] * W
    if BUG == "eager" and float(args["x"].sum()) > 0:
        y = y * 1.5
    if BUG == "seq" and args.get("seq"):
        y = y + 1.0
    if BUG == "shared":
        if SHARED is None:
            SHARED = torch.empty_like(y)
        SHARED.copy_(y)
        return SHARED
    return y


def _x(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(4, 8, generator=g) + 0.5


def eager_cases(h, meta):
    return [{"args": {"x": _x(1)}, "ref": None, "sig": "e1"}, {"args": {"x": _x(2)}, "ref": None, "sig": "e2"}]


def random_shapes(h, meta):
    return [{"sig": "r", "make_inputs": lambda rng: {"x": torch.randn(4, 8, generator=rng)}}]


def sequence_cases(h, meta):
    return [{"args": {"x": _x(3), "seq": True}, "ref": None, "sig": "s1"},
            {"args": {"x": _x(4), "seq": True}, "ref": None, "sig": "s2", "tol": 0.5}]


def independence_pair(h, meta):
    return {"x": _x(5)}, {"x": _x(6)}


def timing_cases(h, meta):
    return [{"sig": "t1", "args": {"x": _x(7)}}]
"""

META = {"ut_mode": "lite", "tp": 1, "tol": 0.01, "regime": {"enforce_eager": True}, "random_draws": 2,
        "target_callable": "fake:fn"}


def _rank(rx, task, monkeypatch, bug=""):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("MK_TEST_BUG", bug)
    saved = list(sys.path)
    try:
        return rx._Rank(task)
    finally:
        sys.path[:] = saved


def _legs(rx, task, monkeypatch, bug):
    """oracle + refs on the native leg, correct on the candidate leg (bug), through _Rank.do."""
    blob = os.path.join(task, "_baseline_random")
    nat = _rank(rx, task, monkeypatch)
    o = nat.do("oracle", baseline_blob=blob)
    refs = nat.do("refs", baseline_blob=blob)
    nat.close()
    cand = _rank(rx, task, monkeypatch, bug)
    c = cand.do("correct", baseline_blob=blob)
    return o, refs, c


def test_rank_installs_judges(tmp_path, monkeypatch, torch, rx):
    meta = dict(META, compare={"form": "decoder_residual", "out_scale": {"branch": 2.0},
                               "topk_out": {"form": "sequence_positions"}},
                judge_options={"judge_fix": "t25b/1"})
    task = _task(tmp_path, meta, HOOKS)
    rk = _rank(rx, task, monkeypatch)
    assert getattr(rk.h._correct_one, "_mk_s6", False)                  # S-6
    assert rk.cmp.is_judged(rk.h.correct)                                # topk_out from meta.compare.topk_out
    assert getattr(rk.h.correct, "_mk_out_scale", False)                 # T25b hook wraps every assignment
    meta2 = dict(META, compare={"form": "decoder_residual", "out_scale": {"branch": 2.0}})
    task2 = _task(tmp_path, meta2, HOOKS, name="task2")
    rk2 = _rank(rx, task2, monkeypatch)
    assert not getattr(rk2.h.correct, "_mk_out_scale", False)            # judge_fix not opted in: off


def test_correct_body_via_fake_hook(tmp_path, monkeypatch, torch, rx):
    task = _task(tmp_path, META, HOOKS)
    o, refs, c = _legs(rx, task, monkeypatch, bug="")
    assert refs["ok"] is True and c["ok"] is True, (refs, c)
    assert o["n"] == 2 and c["report"]["independence"] == "ok"
    seq = c["report"]["sequence"]
    assert [r["case"] for r in seq] == ["seq[0]:s1", "seq[1]:s2"]
    assert "tol" not in seq[0] and seq[1]["tol"] == pytest.approx(0.04)   # G-1: min(0.5, fresh_tol = 4 * 0.01)
    for bug, section in (("eager", "eager"), ("seq", "sequence"), ("shared", "independence")):
        _, refs, c = _legs(rx, task, monkeypatch, bug=bug)
        assert refs["ok"] is True
        assert c["ok"] is False, bug
        rep = c["report"][section]
        assert (rep.startswith("FAIL") if isinstance(rep, str) else any(r["correct"] is False for r in rep)), bug


def _blob(torch, tmp_path, outs):
    prefix = str(tmp_path / "_baseline_random")
    torch.save(outs, f"{prefix}.rank0.pt")
    return argparse.Namespace(seed=0, draws=1, baseline_blob=prefix)


class _Hook:
    """A hook object for _correct_body (attributes only where the protocol has them)."""

    def __init__(self, torch, *, seq_bug=False, indep=True, kv=None, w=2.0):
        self.torch, self.seq_bug, self.w = torch, seq_bug, w
        if indep:
            self.independence_pair = lambda h, meta: ({"x": torch.ones(3)}, {"x": torch.zeros(3)})
        if kv is not None:
            self.kv_write_cases, self.kv_written, self.kv_format = kv

    def call(self, args):
        y = args["x"] * self.w
        return y + 1.0 if (self.seq_bug and args.get("seq")) else y

    def eager_cases(self, h, meta):
        t = self.torch
        return [{"args": {"x": t.ones(3)}, "ref": t.ones(3) * 2, "sig": "a"},
                {"args": {"x": t.full((3,), 2.0)}, "ref": t.full((3,), 4.0), "sig": "b"}]

    def random_shapes(self, h, meta):
        return [{"sig": "r", "make_inputs": lambda rng: {"x": self.torch.full((3,), 3.0)}}]

    def sequence_cases(self, h, meta):
        t = self.torch
        return [{"args": {"x": t.ones(3), "seq": True}, "ref": t.ones(3) * 2, "sig": "s"}]


def test_correct_body_and(tmp_path, torch, rx, h):
    meta = dict(META)
    a = _blob(torch, tmp_path, {"r|0": torch.full((3,), 6.0)})

    def run(hook, book=None):
        return rx._correct_body(h, hook, meta, a, 0, torch, book or rx.RefBook(h))

    assert run(_Hook(torch))["ok"] is True
    r = run(_Hook(torch, seq_bug=True))
    assert r["ok"] is False and any(not c["correct"] for c in r["report"]["sequence"])
    assert r["report"]["eager"] and all(c["correct"] for c in r["report"]["eager"])        # only the sequence failed
    r = run(_Hook(torch, indep=False))
    assert r["ok"] is False and r["report"]["independence"] == "FAIL: cases.independence_pair missing"
    r = rx._correct_body(h, _Hook(torch, indep=False), dict(meta, require_independence=False), a, 0, torch,
                         rx.RefBook(h))
    assert r["ok"] is True and "independence" not in r["report"]          # opted out explicitly: no check
    r = run(_Hook(torch, w=2.5))                         # random draw vs the recorded native output
    assert r["ok"] is False and any(not c["correct"] for c in r["report"]["random"])
    # a graph-deploying regime without a replay bundle: incomplete (never a silent pass)
    r = rx._correct_body(h, _Hook(torch), dict(meta, regime={}), a, 0, torch, rx.RefBook(h))
    assert r["ok"] is False and "replay" in r["incomplete"]


def test_refbook_count_mismatch_fails(tmp_path, torch, rx, h):
    meta = dict(META)
    a = _blob(torch, tmp_path, {"r|0": torch.full((3,), 6.0)})
    rec = rx.RefBook(h)
    assert rx._correct(h, _Hook(torch), meta, a, 0, torch, rec)["ok"] is True
    recorded = rec.dump()
    assert len(recorded["eager"]) == 2 and len(recorded["sequence"]) == 1
    ok = rx._correct(h, _Hook(torch), meta, a, 0, torch, rx.RefBook(h, recorded))
    assert ok["ok"] is True
    short = dict(recorded, eager=recorded["eager"][:1])            # the native leg recorded one comparison fewer
    r = rx._correct(h, _Hook(torch), meta, a, 0, torch, rx.RefBook(h, short))
    assert r["ok"] is False and any("eager" in m for m in r["report"]["native_refs"])
    extra = dict(recorded, sequence=recorded["sequence"] * 2)       # ... or one more
    r = rx._correct(h, _Hook(torch), meta, a, 0, torch, rx.RefBook(h, extra))
    assert r["ok"] is False and any("sequence" in m for m in r["report"]["native_refs"])
    # replaying: the candidate is judged against the native recording, not against the case's ref
    wrong = dict(recorded, eager=[t + 1.0 for t in recorded["eager"]])
    r = rx._correct(h, _Hook(torch), meta, a, 0, torch, rx.RefBook(h, wrong))
    assert r["ok"] is False


def test_kv_write_far_differ(torch, rx, h):
    assert (rx.KV_WRITE_MAX_FAR, rx.KV_WRITE_MAX_DIFFER, rx.KV_WRITE_ABS_FLOOR) == (0.01, 0.25, 2.0 ** -5)
    n = 1000
    before = torch.zeros(n)
    native = torch.ones(n)                       # every entry written; rms 1 -> the one-code floor is 2^-5

    def judge(k_near, k_far):
        cand = native.clone()
        cand[:k_near] += 0.02                    # within one code (<= 2^-5 * rms)
        cand[k_near:k_near + k_far] += 0.05      # more than one code apart
        return rx.correct_kv_cache((cand, before), native, "bf16")

    assert judge(0, 0)[:2] == (True, 0.0)
    assert judge(250, 0)[0] is True              # differ 250 <= 0.25 n
    assert judge(251, 0)[0] is False             # differ 251 > 0.25 n
    assert judge(0, 10)[0] is True               # far 10 <= 0.01 n
    r = judge(0, 11)
    assert r[0] is False and "11 more than one bf16 code apart" in r[2]
    skipped = rx.correct_kv_cache((before.clone(), before), native, "bf16")      # the candidate skipped the write
    assert skipped[0] is False
    assert rx.correct_kv_cache((before.clone(), before), before.clone(), "bf16")[0] is True   # nothing written
    # check_kv_write through the RefBook, as the legs run it: the native leg records, the candidate is judged
    cache = torch.zeros(4)
    cases = [{"sig": "k", "args": {"v": 1.0}, "seed": torch.zeros(4)}]

    def write(args):
        cache.fill_(args["v"])

    def skip(args):
        cache.zero_()

    def checked(book):
        return book.wrap("kv_write", rx.check_kv_write, attr="correct_kv_cache", owner=rx.KV_CHECK)

    rec = rx.RefBook(h)
    assert checked(rec)(write, cases, lambda args: cache.clone(), "bf16")[0] is True
    recorded = rec.dump()
    assert len(recorded["kv_write"]) == 1
    ok, rep = checked(rx.RefBook(h, recorded))(write, cases, lambda args: cache.clone(), "bf16")
    assert ok is True and rep[0]["case"] == "kv_write[0]:k" and rep[0]["max_rel_err"] is None
    ok, rep = checked(rx.RefBook(h, recorded))(skip, cases, lambda args: cache.clone(), "bf16")
    assert ok is False                                                   # a skipped write fails at every tol
    assert rx.KV_CHECK.correct_kv_cache is rx.correct_kv_cache          # the swap is undone


def test_kv_bytes_exact(torch, rx):
    s = torch.zeros(64)
    b = torch.arange(64, dtype=torch.float32) % 256
    assert rx.correct_kv_bytes((b.clone(), s), b, "bytes:u8")[0] is True
    a = b.clone()
    a[5] += 1                                                       # one byte one apart: packed records are exact
    ok, frac, note = rx.correct_kv_bytes((a, s), b, "bytes:u8")
    assert ok is False and "compared exactly" in note
    assert rx.correct_kv_bytes((b[:32].clone(), s[:32]), b, "bytes:u8")[0] is False      # shape
    assert rx.correct_kv_bytes((s.clone(), s), s.clone(), "bytes:u8")[:2] == (True, 0.0)  # nothing written
    # the multi-cache compare routes bytes:* here and fp32 state through bf16 codes
    cmp = rx.kv_compare(rx.correct_kv_cache, None)
    assert cmp((a, s), b, "bytes:u8")[0] is False
    x = torch.ones(16)
    assert cmp((x + 1e-4, torch.zeros(16)), x, "fp32")[0] is True


class _Ctl:
    def agree(self, ok):
        return bool(ok)


def test_draw_picker_redraw_stride(torch, rx):
    assert (rx.REDRAWS, rx.REDRAW_STRIDE) == (64, 1000)
    seen = []

    class Cases:
        good_after = 3

        @staticmethod
        def call(args):
            seen.append(args)
            return torch.tensor([float(args)])

        @staticmethod
        def informative(out, with_alt=True):
            return len(seen) > Cases.good_after

    make = lambda g: g.initial_seed()                # noqa: E731
    pick = rx._draw_picker(Cases, _Ctl(), torch, "cpu")
    sd, out = pick(make, 7, label="r")
    assert seen == [7, 1007, 2007, 3007] and sd == 3007 and float(out) == 3007.0
    assert sorted(pick.screened) == ["r|1007", "r|2007", "r|7"] and not pick.blind
    seen.clear()
    Cases.good_after = 10 ** 6                       # never informative: REDRAWS + 1 tries, then blind
    pick = rx._draw_picker(Cases, _Ctl(), torch, "cpu")
    sd, _ = pick(make, 5, label="r")
    assert len(seen) == rx.REDRAWS + 1 and sd == 5 + rx.REDRAWS * rx.REDRAW_STRIDE and pick.blind == ["r|5"]
    seen.clear()

    class Plain:                                     # no informative hook: the first draw is kept
        call = staticmethod(Cases.call)
    assert rx._draw_picker(Plain, _Ctl(), torch, "cpu")(make, 9)[0] == 9 and seen == [9]


def test_graph_capture_failure_is_fail(torch, rx, h):
    if torch.cuda.is_available():
        pytest.skip("CPU-only test (capture must fail)")
    check = rx.check_graph_replay_agreed(h, torch, _CtlB(), cases_mod=object(), settle_s=0.0)
    ok, per = check(lambda c: None, lambda: None, lambda: torch.ones(1), [{"ref": torch.ones(1), "sig": "a"}], 0.01)
    assert ok is False and per[0]["note"] == "capture failed on at least one rank"
    # harness_lib's own check would have SKIPPED (pass) here: the agreed one replaces it in every rank
    assert h.check_graph_replay(lambda c: None, lambda: None, lambda: torch.ones(1),
                                [{"ref": torch.ones(1)}], 0.01)[0] is True


class _CtlB(_Ctl):
    def barrier(self):
        pass


# ---------------------------------------------------------------------------------------------------------
# main: refusals and the output contract
# ---------------------------------------------------------------------------------------------------------

def _main(rx, task, argv):
    buf = io.StringIO()
    saved = list(sys.path)
    try:
        with redirect_stdout(buf):
            code = rx.main(task, argv)
    finally:
        sys.path[:] = saved
    return code, buf.getvalue()


def test_integrity_mismatch_exit2(tmp_path, monkeypatch, rx):
    task = _task(tmp_path, dict(META), HOOKS)
    sha = rx.sha256_path(os.path.join(task, "layer_hooks.py"))
    meta = dict(META, integrity={"layer_hooks.py": sha, "mk_ut": rx.sha256_path(os.path.join(task, "mk_ut"))})
    with open(os.path.join(task, "meta.json"), "w") as fh:
        json.dump(meta, fh)
    assert rx.verify_integrity(task, meta) == []
    with open(os.path.join(task, "mk_ut", "compare.py"), "a") as fh:       # an edited vendored file
        fh.write("\n# edited\n")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    code, out = _main(rx, task, ["--correctness"])
    assert code == 2 == rx.EXIT_ENV and out.startswith("INTEGRITY: FAIL mk_ut: sha256 ")
    os.remove(os.path.join(task, "layer_hooks.py"))
    code, out = _main(rx, task, [])
    assert code == 2 and "layer_hooks.py: missing" in out


def test_lease_group_refusal(tmp_path, monkeypatch, rx):
    meta = dict(META, tp=2)
    with pytest.raises(rx.LeaseError, match="tp=2"):
        rx.lease_group(meta, {"HIP_VISIBLE_DEVICES": "3"})
    with pytest.raises(rx.LeaseError, match="unset"):
        rx.lease_group(meta, {})
    with pytest.raises(rx.LeaseError, match="outside"):
        rx.lease_group(meta, {"GEAK_GPU_GROUP": "2,3", "HIP_VISIBLE_DEVICES": "3,4"})
    with pytest.raises(rx.LeaseError, match="repeats"):
        rx.lease_group(meta, {"HIP_VISIBLE_DEVICES": "3,3"})
    assert rx.lease_group(meta, {"HIP_VISIBLE_DEVICES": "4,5,6"}) == (None, ["4", "5"])
    assert rx.lease_group(meta, {"GEAK_GPU_GROUP": "6,7"}) == (None, ["6", "7"])
    assert rx.lease_group(meta, {"GEAK_GPU_GROUP": "5,6,7", "HIP_VISIBLE_DEVICES": "6,7"}) == (None, ["6", "7"])
    task = _task(tmp_path, meta, HOOKS)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "3")
    monkeypatch.delenv("GEAK_GPU_GROUP", raising=False)
    code, out = _main(rx, task, [])
    assert code == 2 and out.startswith("GPU_GROUP: FAIL ")


def test_margin_controls_stub(tmp_path, rx):
    task = _task(tmp_path, dict(META), HOOKS)
    code, out = _main(rx, task, ["--margin-controls", "--out", str(tmp_path / "m.json")])
    assert code == 2 and "not available in S1 (Module B, S3)" in out and not (tmp_path / "m.json").exists()


class _Pool:
    def __init__(self, label):
        self.profile = {"label": label}

    def close(self, kill=False):
        pass


class _FakeH:
    UT_HARNESS_INCOMPLETE_SENTINEL = "UT_HARNESS_INCOMPLETE"

    @staticmethod
    def build_candidate_overlay(task, meta):
        return "base", "cand"

    @staticmethod
    def serving_weighted_speedup(per_case, meta):
        return {"weighted": 1.25, "reason": "two buckets unserved"}


def _wire(rx, monkeypatch, task, *, ok=True, incomplete=()):
    with open(os.path.join(task, "mk_ut", "synth_ref.py"), "w") as fh:     # the reference step, stubbed
        fh.write("def build(task, widen=True):\n    return {'ok': True, 'built': False, 'key': 'k', 'seconds': 0.0}\n")
    done = concurrent.futures.Future()
    done.set_result(None)
    monkeypatch.setattr(rx, "start_legs", lambda task, meta: (_FakeH, "base", "cand", done))
    monkeypatch.setattr(rx, "open_pools", lambda task, specs, timeout=0: {s[0]: _Pool(s[0]) for s in specs})
    monkeypatch.setattr(rx, "close_pools", lambda pools, kill=False: None)
    monkeypatch.setattr(rx, "run_correctness", lambda task, meta, **kw: (ok, list(incomplete), {"rank0": {}},
                                                                         {"max_rel_err": 0.001, "cases": 2}))
    per_case = [{"sig": "decode_b8", "baseline_ms": 1.0, "optimized_ms": 0.8, "speedup": 1.25, "reps": 3, "clean": 3,
                 "timing_status": "ok", "pair_ratios": [1.25, 1.24, 1.26], "contended_pairs": [], "ratio_spread": 0.01,
                 "backoff_s": 0.0, "host_load": [0.1, 0.2], "rank_ms": {"baseline": [1.0], "current": [0.8]}}]
    receipt = {"decode_b8": {"baseline": {"primed": True, "host_ms": 0.1}, "current": {"primed": True, "host_ms": 0.1},
                             "cache_mode": "read-evict"}}
    monkeypatch.setattr(rx, "measure_legs", lambda *a, **kw: (per_case, receipt))
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")


def test_output_lines_format(tmp_path, monkeypatch, rx):
    task = _task(tmp_path, dict(META, workload={"cases": []}), HOOKS)
    _wire(rx, monkeypatch, task)
    code, out = _main(rx, task, [])
    lines = out.splitlines()
    assert code == 0, out
    assert lines[0].startswith("UT_LITE_REF: ") and json.loads(lines[0].split(": ", 1)[1])["ok"] is True
    assert "CORRECTNESS: PASS" in lines
    noise = json.loads(next(ln for ln in lines if ln.startswith("BASELINE_NOISE: ")).split(": ", 1)[1])
    assert noise == {"max_rel_err": 0.001, "cases": 2, "tol": 0.01}
    case = next(ln for ln in lines if ln.startswith("case "))
    assert re.fullmatch(r"case decode_b8: baseline_ms=1\.0 optimized_ms=0\.8 speedup=1\.25 reps=3 clean=3 timing=ok "
                        r"pair_ratios=\[1\.25, 1\.24, 1\.26\] contended_pairs=\[\] ratio_spread=0\.01 backoff_s=0\.0 "
                        r"host_load=\[0\.1, 0\.2\] rank_ms=\{.*\}", case), case
    # U-R1: space form, exactly what the V5 reader greps (`GEAK_GEOMEAN_SPEEDUP [^[:space:]]+`)
    assert "GEAK_GEOMEAN_SPEEDUP 1.25" in lines
    assert "GEAK_WEIGHTED_SPEEDUP 1.25" in lines and "GEAK_WEIGHTED_NOTE two buckets unserved" in lines
    assert not any(re.match(r"GEAK_(GEOMEAN|WEIGHTED)_\w+:", ln) for ln in lines)
    rec = json.loads(next(ln for ln in lines if ln.startswith("GEAK_TIMING_RECEIPT: ")).split(": ", 1)[1])
    assert rec["version"] == "geak_timing_receipt/v2" and rec["all_primed"] is True and rec["world_size"] == 1
    assert lines[-1].startswith("UT_PHASES: ")
    # correctness only: no timing lines; FAIL -> exit 1; incomplete -> exit 3 with the sentinel
    code, out = _main(rx, task, ["--correctness"])
    assert code == 0 and "GEAK_GEOMEAN_SPEEDUP" not in out
    _wire(rx, monkeypatch, task, ok=False)
    code, out = _main(rx, task, [])
    assert code == 1 and "CORRECTNESS: FAIL" in out.splitlines() and "GEAK_GEOMEAN_SPEEDUP" not in out
    _wire(rx, monkeypatch, task, ok=False, incomplete=["no replay bundle"])
    code, out = _main(rx, task, [])
    assert code == 3 and "UT_HARNESS_INCOMPLETE: no replay bundle" in out.splitlines()
    assert "CORRECTNESS:" not in "\n".join(ln for ln in out.splitlines() if not ln.startswith("CORRECTNESS_REPORT"))


def test_sequence_case_tol_capped(torch, rx, h):
    """G-1: a hook-supplied case tol never loosens the judge: min(case tol, compare.fresh_tol(meta))."""
    x = torch.ones(8)
    meta = {"tol": 0.01}
    out = x * 1.1          # |d| = 0.1; bound for ones = atol + tol*|r| = 2 tol: passes at 0.5, fails at fresh 0.04
    cases = [{"args": {}, "ref": x, "sig": "f", "tol": 0.5}]
    ok, rep = rx.check_correct_sequence(h, lambda a: out, cases, 0.01, meta=meta)
    assert ok is False and rep[0]["tol"] == pytest.approx(0.04)
    ok, rep = rx.check_correct_sequence(h, lambda a: out, cases, 0.01)              # no meta: the layer tol
    assert ok is False and rep[0]["tol"] == 0.01
    small = [{"args": {}, "ref": x, "sig": "f", "tol": 0.02}]                       # a stricter case tol is kept
    assert rx.check_correct_sequence(h, lambda a: x * 1.05, small, 0.01, meta=meta)[0] is False   # 0.05 > 2 * 0.02
    ok, rep = rx.check_correct_sequence(h, lambda a: x * 1.05, cases, 0.01, meta=meta)
    assert ok is True and rep[0]["tol"] == pytest.approx(0.04)          # 0.05 <= 2 * 0.04: the capped tol still holds
    assert rx.case_tol({"tol": "junk"}, 0.01, meta) == pytest.approx(0.04)
    assert rx.case_tol({"tol": float("nan")}, 0.01, meta) == pytest.approx(0.04)
    assert rx.case_tol({}, 0.01, meta) == 0.01
    assert rx.case_tol({"tol": 0.5}, 0.01, {"tol": 0.01, "numerics": {"fresh_tol": 0.03}}) == 0.03


def test_run_ranks(tmp_path, monkeypatch, rx):
    """The exposed launcher: one process per leased id, rank env, per-rank JSON; a failing rank stops all."""
    task = _task(tmp_path, dict(META, tp=2), HOOKS)
    script = tmp_path / "rank_probe.py"
    script.write_text(textwrap.dedent("""
        import json, os, sys, time
        r = int(os.environ["RANK"])
        if sys.argv[1:] == ["fail"] and r == 1:
            sys.exit(5)
        if sys.argv[1:] == ["fail"]:
            time.sleep(30)
        json.dump({"rank": r, "world": os.environ["WORLD_SIZE"], "hip": os.environ["HIP_VISIBLE_DEVICES"],
                   "task": os.environ["MK_TASK_DIR"]}, open(os.environ["MK_RANK_OUT"], "w"))
    """))
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "6,7")
    monkeypatch.delenv("GEAK_GPU_GROUP", raising=False)
    res = rx.run_ranks(task, str(script), [], timeout=60)
    assert [r.returncode for r in res] == [0, 0]
    assert [r.out["rank"] for r in res] == [0, 1] and res[0].out["hip"] == "6,7" and res[1].out["world"] == "2"
    res = rx.run_ranks(task, str(script), ["fail"], timeout=60)
    assert res[1].returncode == 5 and res[0].returncode != 0 and res[0].out is None
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "6")
    with pytest.raises(rx.LeaseError):
        rx.run_ranks(task, str(script), [], timeout=60)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "6,7")
    with open(os.path.join(task, "meta.json"), "w") as fh:
        json.dump(dict(META, tp=2, integrity={"layer_hooks.py": "0" * 64}), fh)
    with pytest.raises(rx.IntegrityError):
        rx.run_ranks(task, str(script), [], timeout=60)
