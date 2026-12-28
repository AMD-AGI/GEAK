"""MKPROD (2026-12-22): the report-only production-regime speed record (judge/prod_timing.py + the cold_verify hook),
CPU only: fake legs / fake timings. The invariance tests run the real judge child (`cold_verify _run`) in-process with
the stage judges replaced, and prove the verdict's ok / problems / warnings / exit (every key but ``prod_timing``)
is identical with the production leg passing, failing, contended, timing out, raising, absent, and with no regime."""
import hashlib
import json
import os
import sys

import pytest

from conftest import JUDGE, LA
import cold_verify as cv
import prod_timing as PT
from test_cold_verify import _sha, _w

sys.path.insert(0, os.path.join(LA, "skills", "layer-optimize", "tools"))
import final_report as FR  # noqa: E402
import pack_handback as PH  # noqa: E402

RUN_ENV = {"HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1", "VLLM_ROCM_USE_AITER": "1", "VLLM_ROCM_USE_AITER_LINEAR": "0",
           "VLLM_ROCM_USE_AITER_MOE": "0"}
PROD_ENV = {"HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1", "VLLM_ROCM_USE_AITER": "1"}
FLAGS = ["--tensor-parallel-size", "2"]


def t19_meta(**kw):
    """The T19 shape (vLLM frozen with AITER linear / MoE off; production = AITER on, the two variables dropped)."""
    m = {"tp": 2, "judge_options": {}, "regime": {"serve_flags": list(FLAGS), "env": dict(RUN_ENV)},
         "native_envs": {"reference": dict(RUN_ENV), "speed_baseline": dict(PROD_ENV)},
         "freeze_overrides": [{"env": {"VLLM_ROCM_USE_AITER_LINEAR": "0", "VLLM_ROCM_USE_AITER_MOE": "0"},
                               "source": "recorded"}]}
    m.update(kw)
    return m


def case_line(sig, b, o, cp=(), timing="ok"):
    return (f"case {sig}: baseline_ms={b} optimized_ms={o} speedup={b / o} reps=3 clean={3 - len(cp)} timing={timing} "
            f"pair_ratios={json.dumps([round(b / o, 4)] * 3)} contended_pairs={json.dumps(list(cp))} ratio_spread=0.01 "
            f"backoff_s=0.0 host_load=[0.5, 0.6] rank_ms={json.dumps({'baseline': [b, b], 'current': [o, o]})}")


def bench_out(rows, gm=None, weighted=None):
    lines = ["UT_LITE_REF: {\"ok\": true}"] + [case_line(*r) for r in rows]
    import math
    gm = gm if gm is not None else math.exp(sum(math.log(r[1] / r[2]) for r in rows) / len(rows))
    lines.append(f"GEAK_GEOMEAN_SPEEDUP {gm}")
    if weighted is not None:
        lines.append(f"GEAK_WEIGHTED_SPEEDUP {weighted}")
    return "\n".join(lines) + "\n"


L1_LOG = bench_out([("w8_ctx1024", 2.0, 1.0), ("w64_ctx4096", 4.0, 2.0)]).replace("UT_LITE_REF", "CORRECTNESS: PASS\nX")
PROD_OK = bench_out([("w8_ctx1024", 1.5, 1.0), ("w64_ctx4096", 3.0, 2.0)], weighted=1.45)


class FakeLeg:
    """prod_timing._RUN: the prepare step and the --benchmark leg (records the env the leg got)."""

    def __init__(self, bench=PROD_OK, rc=0, timeout=False, prep_ok=True, raises=False):
        self.bench, self.rc, self.timeout, self.prep_ok, self.raises, self.calls = bench, rc, timeout, prep_ok, raises, []

    def __call__(self, cmd, env, cwd, timeout):
        self.calls.append((list(cmd), dict(env), cwd))
        if self.raises:
            raise RuntimeError("leg exploded")
        if "prepare" in cmd:
            ok = {"ok": self.prep_ok, "how": "run_regime_cache"} if self.prep_ok else {"ok": False, "error": "no ref"}
            return (0 if self.prep_ok else 1), PT.PREP_LINE + json.dumps(ok) + "\n", False
        if self.timeout:
            return -9, "partial\n", True
        return self.rc, self.bench, False


# ------------------------------------------------------------------------------------------------------------------
# unit: regime, leg env, leg meta, parsing
# ------------------------------------------------------------------------------------------------------------------

def test_regimes_t19_shape(tmp_path):
    run, prod, src, same, leg_env = PT.regimes(str(tmp_path), t19_meta())
    assert run == {"serve_flags": FLAGS, "env": RUN_ENV} and prod["env"] == PROD_ENV and not same
    assert src == "meta.native_envs" and leg_env == PROD_ENV
    v = PT.regime_view(run, prod, src, leg_env)
    assert v["env_dropped"] == ["VLLM_ROCM_USE_AITER_LINEAR", "VLLM_ROCM_USE_AITER_MOE"] and v["env_set"] == {}
    assert not v["flags_differ"]


def test_regimes_none_and_same(tmp_path):
    m = {"tp": 2, "regime": {"serve_flags": FLAGS, "env": RUN_ENV}}
    assert PT.regimes(str(tmp_path), m)[1] is None
    m["deploy_regime"] = {"serve_flags": FLAGS, "env": RUN_ENV}       # a legacy record equal to the run regime
    run, prod, src, same, _ = PT.regimes(str(tmp_path), m)
    assert prod == run and same and src == "meta.deploy_regime"


def test_regimes_disagree_is_an_error_record(tmp_path):
    m = t19_meta(deploy_regime={"serve_flags": FLAGS, "env": {"X": "1"}})
    with pytest.raises(ValueError):
        PT.regimes(str(tmp_path), m)


def test_leg_meta_and_env():
    m = t19_meta(perf_baseline={"kind": "kernel_src", "dir": "seed_src"})
    lm = PT.leg_meta(m, {"serve_flags": ["--x"], "env": PROD_ENV}, PROD_ENV)
    assert lm["regime"]["env"] == PROD_ENV and lm["regime"]["serve_flags"] == FLAGS and "perf_baseline" not in lm
    assert m["regime"]["env"] == RUN_ENV                     # the input is not mutated
    base = dict(RUN_ENV, PATH="/bin", MK_PROBE="1", MK_UT_LITE_CACHE_DIR="/elsewhere")
    env = PT.leg_process_env(base, RUN_ENV, PROD_ENV, "/c", "4,5", "/t")
    assert "VLLM_ROCM_USE_AITER_MOE" not in env and "VLLM_ROCM_USE_AITER_LINEAR" not in env
    assert env["VLLM_ROCM_USE_AITER"] == "1" and env["MK_UT_LITE_CACHE_DIR"] == "/c" and "MK_PROBE" not in env
    assert env["HIP_VISIBLE_DEVICES"] == "4,5" and env["PATH"] == "/bin"
    env = PT.leg_process_env(base, RUN_ENV, PROD_ENV, "/c", "4,5", "/t", launch={"VLLM_ROCM_USE_AITER_MOE": "1"})
    assert env["VLLM_ROCM_USE_AITER_MOE"] == "1" and "VLLM_ROCM_USE_AITER_LINEAR" not in env   # the launch value


def test_parse_benchmark_real_line_format():
    pb = PT.parse_benchmark(PROD_OK + "GEAK_WEIGHTED_NOTE no workload weights for w8\n")
    assert set(pb["cases"]) == {"w8_ctx1024", "w64_ctx4096"}
    assert pb["cases"]["w8_ctx1024"]["native_ms"] == 1.5 and pb["cases"]["w8_ctx1024"]["candidate_ms"] == 1.0
    assert pb["weighted"] == 1.45 and pb["weighted_note"] == "no workload weights for w8"
    assert abs(pb["geomean"] - 1.5) < 1e-9


# ------------------------------------------------------------------------------------------------------------------
# stage_record on a fake judged workspace
# ------------------------------------------------------------------------------------------------------------------

def _scratch(tmp_path, meta):
    task, ws, jw = tmp_path / "task", tmp_path / "in" / "workspace", tmp_path / "jw"
    _w(str(task / "meta.json"), meta)
    _w(str(ws / "meta.json"), meta)
    _w(str(ws / "kernel_src" / "mk_full.py"), "K = 1\n")
    _w(str(ws / "unittest.py"), "raise SystemExit(9)\n")
    _w(str(jw / "l1.log"), L1_LOG)
    body = {"ok": True, "problems": [], "warnings": [], "speedup": 2.0, "weighted_speedup": 1.9,
            "checks": {"l1": {"log": str(jw / "l1.log")}}}
    return str(task), str(ws), str(jw), body


def _rec(tmp_path, monkeypatch, leg, meta=None, body=None, enabled=True):
    task, ws, jw, b = _scratch(tmp_path, meta or t19_meta())
    monkeypatch.setattr(PT, "_RUN", leg)
    return PT.stage_record("direct", task=task, ws=ws, body=body or b, jwork=jw, gpu_ids="4,5", enabled=enabled)


def test_record_ok(tmp_path, monkeypatch):
    leg = FakeLeg()
    r = _rec(tmp_path, monkeypatch, leg)
    assert r["status"] == "ok" and r["schema"] == PT.SCHEMA and "report-only" in r["report_only"]
    assert abs(r["speedup_vs_native_prod"] - 1.5) < 1e-9 and r["weighted_speedup_vs_native_prod"] == 1.45
    assert r["speedup_vs_native_run"] == 2.0 and r["weighted_speedup_vs_native_run"] == 1.9
    assert r["native_prod_s"] == {"w8_ctx1024": 0.0015, "w64_ctx4096": 0.003}
    assert r["candidate_prod_s"] == {"w8_ctx1024": 0.001, "w64_ctx4096": 0.002}
    assert r["native_run_s"] == {"w8_ctx1024": 0.002, "w64_ctx4096": 0.004}
    assert r["prod_vs_run_native"] == {"w8_ctx1024": 0.75, "w64_ctx4096": 0.75}
    assert r["measured"]["native"] == "production regime" and r["measured"]["candidate"] == "production regime"
    assert r["measured"]["applied"] == "production env (serve flags equal)" and r["why"] == ""
    assert r["prod_regime"]["env_dropped"] == ["VLLM_ROCM_USE_AITER_LINEAR", "VLLM_ROCM_USE_AITER_MOE"]
    assert isinstance(r["gpu_seconds"], float)
    cmd, env, cwd = leg.calls[-1]
    assert cmd[-1] == "--benchmark" and "--correctness" not in cmd     # never a correctness leg in the prod regime
    assert "VLLM_ROCM_USE_AITER_MOE" not in env and env["HIP_VISIBLE_DEVICES"] == "4,5"
    lm = json.load(open(os.path.join(cwd, "meta.json")))
    assert lm["regime"]["env"] == PROD_ENV and lm["regime"]["serve_flags"] == FLAGS
    # the judged workspace itself is untouched
    assert json.load(open(os.path.join(str(tmp_path), "in", "workspace", "meta.json")))["regime"]["env"] == RUN_ENV


def test_record_contended(tmp_path, monkeypatch):
    bench = bench_out([("w8_ctx1024", 1.5, 1.0, [1, 2]), ("w64_ctx4096", 3.0, 2.0, [0])])
    r = _rec(tmp_path, monkeypatch, FakeLeg(bench=bench))
    assert r["status"] == "contended" and r["contended_buckets"] == ["w8_ctx1024"]     # 2 of 3 pairs; 1 of 3 is not
    assert r["buckets"]["w64_ctx4096"]["contended_pairs"] == [0]
    assert r["speedup_vs_native_prod"] is not None and "not trustworthy" in r["why"]


@pytest.mark.parametrize("leg,want", [
    (FakeLeg(bench="INTEGRITY: FAIL x\n", rc=4), "exit 4"),
    (FakeLeg(bench="UT_LITE_REF: {}\nGEAK_GEOMEAN_SPEEDUP 1.0\n"), "exit 0"),      # no case lines
    (FakeLeg(timeout=True), "timeout"),
    (FakeLeg(prep_ok=False), "prepare"),
    (FakeLeg(raises=True), "leg exploded"),
])
def test_record_errors(tmp_path, monkeypatch, leg, want):
    r = _rec(tmp_path, monkeypatch, leg)
    assert r["status"] == "error" and want in r["why"], r
    assert "speedup_vs_native_prod" not in r and r["speedup_vs_native_run"] == 2.0


def test_record_one_contended_pair_is_ok(tmp_path, monkeypatch):
    r = _rec(tmp_path, monkeypatch, FakeLeg(bench=bench_out([("w8_ctx1024", 1.5, 1.0, [2])])))
    assert r["status"] == "ok" and r["contended_buckets"] == []


def test_record_flags(tmp_path, monkeypatch):
    leg = FakeLeg()
    both = t19_meta()
    both["native_envs"]["speed_baseline_serve_flags"] = FLAGS + ["--enforce-eager"]
    r = _rec(tmp_path / "a", monkeypatch, leg, meta=both)
    assert r["status"] == "ok" and "serve flags NOT applied" in r["measured"]["applied"]
    assert "not applied (env only)" in r["why"] and r["prod_regime"]["flags_differ"]
    only = {"tp": 2, "regime": {"serve_flags": FLAGS, "env": RUN_ENV},
            "deploy_regime": {"serve_flags": FLAGS + ["--enforce-eager"], "env": RUN_ENV}}
    n = len(leg.calls)
    r = _rec(tmp_path / "b", monkeypatch, leg, meta=only)
    assert r["status"] == "not_run" and "serve flags only" in r["why"] and len(leg.calls) == n


def test_one_deadline(tmp_path, monkeypatch):
    """Env-fault reruns share one deadline with prepare (the GPU group is held for a bounded time)."""
    task, ws, jw, _ = _scratch(tmp_path, t19_meta())
    seen = []

    def run(cmd, env, cwd, timeout):
        seen.append(timeout)
        if "prepare" in cmd:
            return 0, PT.PREP_LINE + json.dumps({"ok": True}) + "\n", False
        return 1, "ERROR: Failed to acquire GPU 4 lock after 3 tries\n", False
    monkeypatch.setattr(PT, "_RUN", run)
    monkeypatch.setattr(PT, "_env_fault", lambda rc, out: "lock")
    r = PT.run_leg(ws, {"leg_timeout_s": 100}, {"serve_flags": FLAGS, "env": PROD_ENV}, PROD_ENV, RUN_ENV, jw, "4,5")
    assert r["status"] == "error" and r["attempts"] == 4 and seen[0] == 700
    assert all(t <= 800 for t in seen[1:]) and seen[1] >= seen[-1]


def test_record_no_regime_same_skipped_not_run(tmp_path, monkeypatch):
    leg = FakeLeg()
    r = _rec(tmp_path / "a", monkeypatch, leg, meta={"tp": 2, "regime": {"serve_flags": FLAGS, "env": RUN_ENV}})
    assert r["status"] == "no_regime" and not leg.calls
    same = {"tp": 2, "regime": {"serve_flags": FLAGS, "env": RUN_ENV},
            "deploy_regime": {"serve_flags": FLAGS, "env": RUN_ENV}}
    r = _rec(tmp_path / "b", monkeypatch, leg, meta=same)
    assert r["status"] == "same_as_run_regime" and r["speedup_vs_native_prod"] == 2.0 and not leg.calls
    assert r["weighted_speedup_vs_native_prod"] == 1.9 and r["native_prod_s"] == r["native_run_s"]
    r = _rec(tmp_path / "c", monkeypatch, leg, enabled=False)
    assert r["status"] == "skipped" and not leg.calls and PT.DRY_ENV in r["why"]
    bad = {"ok": False, "problems": ["l1: not correct"], "speedup": None}
    r = _rec(tmp_path / "d", monkeypatch, leg, body=bad)
    assert r["status"] == "not_run" and not leg.calls


def test_optimize_record_times_the_winner(tmp_path, monkeypatch):
    task, ws, jw, _ = _scratch(tmp_path, t19_meta())
    win = os.path.join(jw, "wb1", "workspace")
    PT._copy_ws(ws, win)
    _w(os.path.join(jw, "wb1", "gate", "l1.log"), L1_LOG)
    leg = FakeLeg()
    monkeypatch.setattr(PT, "_RUN", leg)
    body = {"ok": True, "status": "accepted", "problems": [], "winner": {"workspace": win, "speedup": 2.0}}
    r = PT.stage_record("optimize", task=task, ws=ws, body=body, jwork=jw, gpu_ids="4,5")
    assert r["status"] == "ok" and r["speedup_vs_native_run"] == 2.0
    assert any(a[0][-1] == "--benchmark" and a[2].startswith(os.path.join(jw, "prod_timing")) for a in leg.calls)
    leg2 = FakeLeg()
    monkeypatch.setattr(PT, "_RUN", leg2)
    r = PT.stage_record("optimize", task=task, ws=ws, body={"status": "unchanged", "problems": []}, jwork=jw,
                        gpu_ids="4,5")
    assert r["status"] == "not_run" and "direct seed" in r["why"] and not leg2.calls


# ------------------------------------------------------------------------------------------------------------------
# prepare: the run-regime reference under the production key (fake synth_ref with the real key / path shape)
# ------------------------------------------------------------------------------------------------------------------

FAKE_SR = '''
import hashlib, json, os
CACHE_DIR_ENV = "MK_UT_LITE_CACHE_DIR"
CACHE_DIR = "cache"
def cache_key(task, meta=None):
    m = json.load(open(os.path.join(task, "meta.json")))
    d = {"env": (m.get("regime") or {}).get("env"), "tp": m.get("tp")}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest(), d
def cache_dir(task):
    return os.environ.get(CACHE_DIR_ENV) or os.path.join(os.path.abspath(task), CACHE_DIR)
def cache_path(task, rank, key):
    return os.path.join(cache_dir(task), f"ref.rank{int(rank)}.{key[:20]}.pt")
def build(task, *, force=False, timeout=3600, cache_to=None, widen=True):
    assert widen is False
    old = os.environ.get(CACHE_DIR_ENV)
    os.environ[CACHE_DIR_ENV] = cache_to
    try:
        key, _ = cache_key(task)
        for r in range(2):
            p = cache_path(task, r, key)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "w").write(f"built{r}")
        return {"ok": True, "built": True}
    finally:
        if old is None:
            os.environ.pop(CACHE_DIR_ENV, None)
'''


def _prep_ws(tmp_path, with_cache):
    ws = tmp_path / "ws"
    _w(str(ws / "meta.json"), t19_meta())
    _w(str(ws / "mk_ut" / "synth_ref.py"), FAKE_SR)
    prod = tmp_path / "prod"
    _w(str(prod / "meta.json"), PT.leg_meta(t19_meta(), {"serve_flags": FLAGS, "env": PROD_ENV}, PROD_ENV))
    _w(str(prod / "mk_ut" / "synth_ref.py"), FAKE_SR)
    run_key = hashlib.sha256(json.dumps({"env": RUN_ENV, "tp": 2}, sort_keys=True).encode()).hexdigest()
    if with_cache:
        for r in range(2):
            _w(str(ws / "cache" / f"ref.rank{r}.{run_key[:20]}.pt"), f"run{r}")
    cache = tmp_path / "cache"
    cache.mkdir()
    return str(ws), str(prod), str(cache), run_key


@pytest.mark.parametrize("with_cache,how,content", [(True, "run_regime_cache", "run"), (False, "built_run_regime", "built")])
def test_prepare_links_the_run_reference(tmp_path, monkeypatch, with_cache, how, content):
    ws, prod, cache, run_key = _prep_ws(tmp_path, with_cache)
    monkeypatch.delenv("MK_UT_LITE_CACHE_DIR", raising=False)
    r = PT.prepare(ws, prod, cache, str(tmp_path / "build"))
    assert r["ok"] and r["how"] == how and r["run_key"] == run_key[:20] and r["prod_key"] != r["run_key"]
    for k in range(2):
        p = os.path.join(cache, f"ref.rank{k}.{r['prod_key']}.pt")
        assert os.path.islink(p) and open(p).read() == f"{content}{k}"
    assert not os.path.isdir(os.path.join(ws, "cache")) or sorted(os.listdir(os.path.join(ws, "cache"))) == \
        [f"ref.rank{k}.{run_key[:20]}.pt" for k in range(2)]           # the run cache is never written


def test_prepare_cli_line(tmp_path, monkeypatch):
    ws, prod, cache, _ = _prep_ws(tmp_path, True)
    out = []
    monkeypatch.setattr("builtins.print", lambda *a, **k: out.append(" ".join(map(str, a))))
    assert PT.main(["prepare", "--run-ws", ws, "--prod-ws", prod, "--cache", cache, "--build-ws", str(tmp_path / "b")]) == 0
    assert out[-1].startswith(PT.PREP_LINE) and json.loads(out[-1][len(PT.PREP_LINE):])["ok"]


# ------------------------------------------------------------------------------------------------------------------
# invariance: the real judge child, the stage judges faked
# ------------------------------------------------------------------------------------------------------------------

@pytest.fixture
def penv(tmp_path, monkeypatch):
    """test_cold_verify.env with a T19-shaped frozen meta (production regime recorded)."""
    return _make_env(tmp_path, monkeypatch, t19_meta())


def _make_env(tmp_path, monkeypatch, meta):
    ut_man = tmp_path / "ut_manifest.json"
    _w(str(ut_man), {"schema": "mk.judge_manifest/1", "runtime": ["judge/rank_exec.py"],
                     "files": {"judge/rank_exec.py": hashlib.sha256(b"RX\n").hexdigest()}})
    files = {f"judge/{n}": _sha(os.path.join(JUDGE, n)) for n in sorted(os.listdir(JUDGE))
             if n.endswith(".py") or n in ("CONSTANTS.json",)}
    man = tmp_path / "la_manifest.json"
    _w(str(man), {"schema": "mk.judge_manifest/1", "files": files, "accepts_ut_manifest": [_sha(ut_man)],
                  "signed": {"by": "test", "status": "PINNED"}})
    monkeypatch.setattr(cv, "MANIFEST", str(man))
    monkeypatch.setattr(cv, "UT_MANIFEST", str(ut_man))
    monkeypatch.delenv("GEAK_GPU_LEASE_ACTIVE", raising=False)
    monkeypatch.delenv(PT.DRY_ENV, raising=False)
    task = tmp_path / "eval" / "layers" / "m_full_tp2_task"
    _w(str(task / "meta.json"), meta)
    _w(str(task / "mk_ut" / "rank_exec.py"), "RX\n")
    _w(str(task / "kernel_src" / "mk_adapter.py"), "NATIVE = 1\n")
    _w(str(task / "facts" / "kv.json"), {"caches": []})
    _w(str(task / "layer_hooks.py"), "def setup(*a): pass\n")
    files, dirs = cv.ut_locked_set(str(task))
    snap = task / "verdict" / "ut.snapshot"
    cv.farm(str(task), list(files), str(snap), readonly=False)
    for d in dirs:
        sub = cv.stage_files(str(task / d), exclude=())
        cv.farm(str(task / d), list(sub), str(snap / d), readonly=False)
    _w(str(task / "verdict" / "ut.inputs.json"), {"schema": cv.SCHEMA_INPUTS, "files": files, "dirs": dirs,
                                                  "env": {"gpu_ids": "0,1", "regime_env": {}, "pythonpath": ""}})
    _w(str(task / "verdict" / "ut.json"), {"ok": True, "judge_signed": True, "judge_manifest_sha": _sha(ut_man),
                                           "inputs_sha": _sha(task / "verdict" / "ut.inputs.json")})
    work = tmp_path / "eval" / "mk" / "full"
    _w(str(work / "contract" / "stages.json"), {"stages": []})
    _w(str(work / "contract" / "ref_stages.py"), "def LAYER(S): pass\n")
    monkeypatch.setenv("MK_VERIFY_SCRATCH", str(tmp_path / "scratch"))
    return {"task": str(task), "work": str(work), "tmp": tmp_path}


class Child:
    """The judge child in-process (cv.main(['_run', ...])): the real _child / judge_stage / MKPROD hook."""

    def __init__(self):
        self.calls = []

    def __call__(self, cmd, env, cwd):
        a = cmd[cmd.index("_run"):]
        self.calls.append(a)
        return cv.main(a), "LA_JUDGE: done"


def _fake_direct(monkeypatch, body):
    sys.path.insert(0, JUDGE)
    import direct_gate

    def check(task, ws, **kw):
        _w(os.path.join(kw["work"], "l1.log"), L1_LOG)
        return json.loads(json.dumps(body))        # no l1 log path: the record falls back to <jwork>/l1.log
    monkeypatch.setattr(direct_gate, "check", check)


def _contract(env):
    from test_cold_verify import Runner
    cv.lock("contract", env["work"], env["task"], "0,1")
    code, _ = cv.verify("contract", env["work"], runner=Runner({"ok": True, "problems": [], "warnings": [],
                                                                "layer_tol": 0.01, "meta_patch": {}}))
    assert code == 0
    ws = os.path.join(env["work"], "direct", "workspace")
    _w(os.path.join(ws, "kernel_src", "mk_full.py"), "K = 1\n")
    _w(os.path.join(ws, "meta.json"), json.load(open(os.path.join(env["task"], "meta.json"))))


VOLATILE = ("prod_timing", "started", "seconds", "inputs_sha", "tag")


def _stable(v):
    return {k: x for k, x in v.items() if k not in VOLATILE}


OK_BODY = {"ok": True, "problems": [], "warnings": ["speedup note"], "speedup": 2.0, "weighted_speedup": 1.9,
           "kernel_src_sha": "abc", "category": None}
FAIL_BODY = {"ok": False, "problems": ["census: 2 launches per layer"], "warnings": [], "speedup": 2.0,
             "kernel_src_sha": "abc", "category": "census"}
LEGS = {"pass": FakeLeg(), "fail": FakeLeg(bench="INTEGRITY: FAIL x\n", rc=4),
        "contended": FakeLeg(bench=bench_out([("w8_ctx1024", 1.5, 1.0, [0, 1, 2])])),
        "timeout": FakeLeg(timeout=True), "raises": FakeLeg(raises=True), "prep_fail": FakeLeg(prep_ok=False)}


@pytest.mark.parametrize("body", [OK_BODY, FAIL_BODY], ids=["direct_ok", "direct_fail"])
def test_direct_verdict_invariant(penv, monkeypatch, body):
    _contract(penv)
    _fake_direct(monkeypatch, body)
    real_hook = cv._prod_timing
    monkeypatch.setattr(cv, "_prod_timing", lambda *a, **k: None)          # pre-MKPROD: no record at all
    cv.lock("direct", penv["work"], penv["task"], "0,1", tag="base")
    base_code, base = cv.verify("direct", penv["work"], tag="base", runner=Child())
    monkeypatch.setattr(cv, "_prod_timing", real_hook)
    seen = {}
    for name, leg in LEGS.items():
        monkeypatch.setattr(PT, "_RUN", leg)
        cv.lock("direct", penv["work"], penv["task"], "0,1", tag=name)
        code, v = cv.verify("direct", penv["work"], tag=name, runner=Child())
        assert code == base_code and v["ok"] == base["ok"] and v["problems"] == base["problems"]
        assert v["warnings"] == base["warnings"] and _stable(v) == _stable(base), name
        on_disk = json.load(open(cv.vpath(penv["work"], "direct", name)))
        assert _stable(on_disk) == _stable(json.load(open(cv.vpath(penv["work"], "direct", "base"))))
        seen[name] = v["prod_timing"]["status"]
    if body is OK_BODY:
        assert seen == {"pass": "ok", "fail": "error", "contended": "contended", "timeout": "error",
                        "raises": "error", "prep_fail": "error"}
    else:
        assert set(seen.values()) == {"not_run"}


def test_hook_exception_is_a_record(penv, monkeypatch):
    _contract(penv)
    _fake_direct(monkeypatch, OK_BODY)
    monkeypatch.setattr(PT, "stage_record", lambda *a, **k: 1 / 0)
    cv.lock("direct", penv["work"], penv["task"], "0,1", tag="r0")
    code, v = cv.verify("direct", penv["work"], tag="r0", runner=Child())
    assert code == 0 and v["ok"] and v["problems"] == [] and v["prod_timing"]["status"] == "error"
    assert "ZeroDivisionError" in v["prod_timing"]["why"]


def test_no_regime_task_invariant(tmp_path, monkeypatch):
    env = _make_env(tmp_path, monkeypatch, {"tp": 2, "judge_options": {},
                                           "regime": {"serve_flags": FLAGS, "env": RUN_ENV}})
    _contract(env)
    _fake_direct(monkeypatch, OK_BODY)
    leg = FakeLeg()
    monkeypatch.setattr(PT, "_RUN", leg)
    cv.lock("direct", env["work"], env["task"], "0,1", tag="r0")
    code, v = cv.verify("direct", env["work"], tag="r0", runner=Child())
    assert code == 0 and v["ok"] and v["prod_timing"]["status"] == "no_regime" and not leg.calls


def test_dry_default_off_and_knob(penv, monkeypatch):
    _contract(penv)
    _fake_direct(monkeypatch, OK_BODY)
    leg = FakeLeg()
    monkeypatch.setattr(PT, "_RUN", leg)
    child = Child()
    code, body, _ = cv.dry("direct", penv["work"], "0,1", runner=child)
    assert code == 0 and body["prod_timing"]["status"] == "skipped" and not leg.calls
    assert child.calls[-1][-2:] == ["--prod-timing", "off"]
    monkeypatch.setenv(PT.DRY_ENV, "1")
    code2, body2, _ = cv.dry("direct", penv["work"], "0,1", runner=child)
    assert code2 == code and body2["prod_timing"]["status"] == "ok" and leg.calls
    monkeypatch.delenv(PT.DRY_ENV)
    code3, body3, _ = cv.dry("direct", penv["work"], "0,1", runner=child, prod_timing=True)
    assert body3["prod_timing"]["status"] == "ok"
    for b in (body2, body3):
        assert {k: x for k, x in b.items() if k not in ("prod_timing", "at")} == \
            {k: x for k, x in body.items() if k not in ("prod_timing", "at")}


def test_verify_cmd_unchanged_and_only_skips(penv, monkeypatch):
    """verify passes no --prod-timing (the child default times it); dry --only probe / static adds no record."""
    _contract(penv)
    _fake_direct(monkeypatch, OK_BODY)
    monkeypatch.setattr(PT, "_RUN", FakeLeg())
    child = Child()
    cv.lock("direct", penv["work"], penv["task"], "0,1", tag="r0")
    cv.verify("direct", penv["work"], tag="r0", runner=child)
    assert "--prod-timing" not in child.calls[-1]
    _, body, _ = cv.dry("direct", penv["work"], "0,1", runner=child, only="probe", prod_timing=True)
    assert "prod_timing" not in body


def _optimize_and_final(penv, monkeypatch, leg):
    import walkback
    import handback_check
    _contract(penv)
    _fake_direct(monkeypatch, OK_BODY)
    monkeypatch.setattr(PT, "_RUN", leg)
    cv.lock("direct", penv["work"], penv["task"], "0,1", tag="r0")
    assert cv.verify("direct", penv["work"], tag="r0", runner=Child())[0] == 0
    cv.accept_direct(penv["work"], "r0")
    lane = os.path.join(str(penv["tmp"]), "lane_ws")
    _w(os.path.join(lane, "kernel_src", "mk_full.py"), "K = 9\n")

    def wb(task, cands, work, **kw):
        win = os.path.join(work, "wb0", "workspace")
        PT._copy_ws(task, win)
        _w(os.path.join(work, "wb0", "gate", "l1.log"), L1_LOG)
        return {"ok": True, "status": "accepted", "problems": [], "warnings": [], "no_verdict": False,
                "winner": {"label": cands[0]["label"] if cands else "c0", "kernel_src_sha": "w1", "speedup": 2.0,
                           "workspace": win}}
    monkeypatch.setattr(walkback, "walkback", wb)
    cv.lock("optimize", penv["work"], penv["task"], "0,1", lane_ws=lane, max_n=2)
    code_o, vo = cv.verify("optimize", penv["work"], runner=Child())
    monkeypatch.setattr(handback_check, "verify_final", lambda *a, **k: {"ok": True, "problems": [], "warnings": []})
    _w(os.path.join(penv["work"], "handback", "support.json"), {})
    cv.lock("final", penv["work"], penv["task"], "0,1")
    code_f, vf = cv.verify("final", penv["work"], runner=Child())
    return code_o, vo, code_f, vf


def test_optimize_and_final_records(penv, monkeypatch):
    code_o, vo, code_f, vf = _optimize_and_final(penv, monkeypatch, FakeLeg())
    assert code_o == 0 and vo["status"] == "accepted" and vo["prod_timing"]["status"] == "ok"
    assert code_f == 0 and vf["ok"]
    pf = vf["prod_timing"]
    assert pf["carried_from"] == cv.vpath(penv["work"], "optimize") and pf["gpu_seconds"] == 0.0
    assert pf["carried_verdict_sha"] == cv.verdict_sha(penv["work"], "optimize")
    assert pf["speedup_vs_native_prod"] == vo["prod_timing"]["speedup_vs_native_prod"]


def test_optimize_and_final_invariant_with_failing_leg(penv, monkeypatch, tmp_path):
    code_o, vo, code_f, vf = _optimize_and_final(penv, monkeypatch, FakeLeg(bench="boom\n", rc=1))
    assert code_o == 0 and vo["ok"] and vo["status"] == "accepted" and vo["problems"] == []
    assert vo["prod_timing"]["status"] == "error" and code_f == 0 and vf["ok"] and vf["problems"] == []
    assert vf["prod_timing"]["status"] == "error" and vf["prod_timing"]["carried_from"].endswith("optimize.json")


def test_final_without_record_says_not_run(tmp_path):
    r = PT.carried("direct", "/w/verdict/direct.json", "s", {"ok": True})
    assert r["status"] == "not_run" and "before MKPROD" in r["why"]


# ------------------------------------------------------------------------------------------------------------------
# reports
# ------------------------------------------------------------------------------------------------------------------

def test_final_report_shows_both_numbers(penv, monkeypatch):
    _optimize_and_final(penv, monkeypatch, FakeLeg())
    rep = FR.report(penv["work"], penv["task"], os.path.join(penv["work"], "final_report.md"))
    assert rep["verdicts"]["direct"]["prod_timing"]["status"] == "ok"
    assert rep["verdicts"]["final"]["prod_timing"]["carried_from"].endswith("optimize.json")
    md = open(os.path.join(penv["work"], "final_report.md")).read()
    assert "## Speed" in md and "vs native (run regime)" in md and "vs native (production regime)" in md
    assert "| direct | 2x | 1.5x | ok |" in md and "report-only" in md
    assert "production regime 1.5x" in md                         # direct rounds line
    label_only = {k: rep[k] for k in ("label", "stage", "reason")}
    for s in ("direct", "optimize", "final"):                       # the label never reads the record
        rep["verdicts"][s].pop("prod_timing", None)
    assert FR.label_of(rep["verdicts"]) == (label_only["label"], label_only["stage"], label_only["reason"])


def test_pack_handback_ut_result_and_notes(tmp_path):
    rec = {"schema": PT.SCHEMA, "status": "ok", "why": "", "speedup_vs_native_prod": 1.5,
           "weighted_speedup_vs_native_prod": 1.45}
    v = {"ok": True, "kernel_src_sha": "abc", "speedup": 2.0, "prod_timing": rec, "checks": {"l1": {}}}
    p = tmp_path / "direct.json"
    _w(str(p), v)
    ut = PH.ut_result_of(str(tmp_path), str(p), v, "direct", "abc", 2)
    assert ut["speedup"] == 2.0 and ut["speedup_vs"] == "native" and ut["speedup_vs_native_prod"] == 1.5
    assert ut["prod_timing"] == rec
    ut0 = PH.ut_result_of(str(tmp_path), str(p), dict(v, prod_timing=None), "direct", "abc", 2)
    assert ut0["speedup_vs_native_prod"] is None
    gate = dict(v, phase="direct", launches_per_layer=1, native_launches_per_layer=9)
    _w(str(tmp_path / "meta.json"), {"tol": 0.01})
    md = PH.notes_md("full", str(tmp_path), None, gate, {"widths": [8], "max_context": 1, "tp": 2, "phases": ["decode"]}, [], {})
    assert "vs native in the run regime 2.0" in md and "vs native (production regime): 1.5x (weighted 1.45x) [ok]" in md


def test_summary_line():
    assert PT.summary(None).endswith("no record")
    assert PT.summary({"status": "contended", "why": "w", "speedup_vs_native_prod": 0.9}) == \
        "vs native (production regime): 0.9x [contended: w]"


def test_body_on_disk_before_the_leg(penv, monkeypatch):
    """A kill during the production leg (runner timeout) leaves the judged body, ok / problems unchanged."""
    _contract(penv)
    _fake_direct(monkeypatch, OK_BODY)

    def killed(*a, **k):
        raise KeyboardInterrupt        # stands in for the runner killing the child mid-leg (not caught by the hook)
    monkeypatch.setattr(PT, "stage_record", killed)

    def child(cmd, env, cwd):
        a = cmd[cmd.index("_run"):]
        try:
            cv.main(a)
        except KeyboardInterrupt:
            return -9, "killed"
        return 0, ""
    cv.lock("direct", penv["work"], penv["task"], "0,1", tag="r0")
    code, v = cv.verify("direct", penv["work"], tag="r0", runner=child)
    assert code == 0 and v["ok"] and v["problems"] == [] and v["warnings"] == OK_BODY["warnings"]
    assert v["prod_timing"]["status"] == "error" and "interrupted" in v["prod_timing"]["why"]
