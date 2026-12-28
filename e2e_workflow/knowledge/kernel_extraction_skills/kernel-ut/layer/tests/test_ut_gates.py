"""CPU tests of judge/ut_gates.py: one test per static gate, the GPU gate order with fake runners, the closed
no_verdict list, smoke_verdict, the OLD-text regression map and the moved bodies on copied OLD frozen tasks."""
import copy
import hashlib
import json
import os
import shutil
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
JUDGE = os.path.join(LAYER, "judge")
FIX = os.path.join(HERE, "fixtures")
sys.dont_write_bytecode = True
if JUDGE not in sys.path:
    sys.path.insert(0, JUDGE)

import ut_gates as U  # noqa: E402

OLD_ROWS = ("T13", "T15", "T11")


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _wj(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1)


# ---------------------------------------------------------------------------------------------------------------
# a tiny synthetic task that passes every static gate
# ---------------------------------------------------------------------------------------------------------------

class FakeFamily:
    def __init__(self):
        self.lint, self.static = [], []

    def load_family(self, path):
        return json.load(open(path))

    def lint_hooks(self, task, meta, fam):
        return list(self.lint)

    def static_family_problems(self, task, meta, fam, iface):
        return list(self.static)

    # MKMTP review F1: J-F5 builds its env with the real family_env / load_cfg (pure functions of the task)
    def family_env(self, *a, **k):
        import family as _real_family
        return _real_family.family_env(*a, **k)

    def load_cfg(self, task, meta):
        import family as _real_family
        return _real_family.load_cfg(task, meta)


class FakeControls:
    def __init__(self):
        self.static_errors, self.categories, self.same = [], [], []
        self.recorded = {}
        self.calls = []

    def task_controls(self, task, meta):
        return []

    def check_task_controls(self, task, meta, rep, graph):
        for e in self.static_errors:
            rep.err(e)

    def default_controls(self, task, meta):
        return ["noop", "scale_out", "skip_kv_write"]

    def build_control_overlay(self, task, meta, name, tol):
        return f"/overlay/{name}"

    def rebind_overlay(self, task, meta, name, impl):
        return f"/overlay/{name}"

    def eval_control(self, name, ok, incomplete, report, tp, graph):
        self.calls.append(("eval_control", name))
        if incomplete:
            return False, {"why": f"leg incomplete: {incomplete}"}
        if name == "scale_out":
            return False, {"why": "a wrong candidate PASSED: the unittest cannot see this bug"}
        return True, {"why": ""}

    def eval_task_control(self, name, spec, ok, incomplete, report, any_check=False, *, required=False):
        return True, {"why": ""}

    def category_problems(self, fam, iface, task_results, controls_json, generic_results, env=None):
        self.calls.append(("category_problems",))
        return list(self.categories)

    def _unrun_controls(self, rep):
        out = []
        for key, what in (("controls", "control"), ("task_controls", "task control")):
            for n, r in sorted((rep.info.get(key) or {}).items()):
                if r.get("verdict") == "FAIL" and str(r.get("why", "")).startswith("control could not run"):
                    out.append(f"{what} {n}")
        return out

    def record_task_controls(self, task, rep, *, into):
        assert into == "verdict"
        self.calls.append(("record", into))
        return dict(self.recorded)

    def same_caught_set(self, meta_record, verdict_record, tol=None):
        assert "negative_controls" in meta_record and tol is not None
        return list(self.same)


class Runtime:
    """Fakes for <task>/mk_ut/<name>.py, keyed by name."""

    def __init__(self):
        self.mods = {"integrity": types.SimpleNamespace(verify_integrity=lambda task, meta, cache=True: []),
                     "synth_ref": types.SimpleNamespace(GENERATOR_VERSION="2")}

    def __call__(self, task, name):
        if name not in self.mods:
            raise ImportError(f"no fake mk_ut/{name}.py")
        return self.mods[name]


GOOD_FACTS = {
    "capture_summary": {"preflight": {"ok": True, "check": "determinism"}},
    "layer": {"boundaries": [], "args": [0, 1], "arg_roles": ["positions", "act"]},
    "framework": {"name": "vllm"},
    "kv": {"caches": [{"key": "model.layers.1.attn", "block_size": 16, "page_shape": [2, 16, 8],
                       "page_dtype": "bfloat16", "value_format": "bf16",
                       "value_profile": {"rms": 1.0}}]},
    "index_sets": {},
    "act_stats": {"args": [{"index": 1, "profile": {"rms": 1.0}}]},
    "steps": {"steps": [{"index": 0}]},
    "workload": {"runs": [{"ctx": 1024}]},
    "weight_stats": {"ranks": {"0": {"params": {}}}},
}
GOOD_CASES = {"schema": "mk.ut_manifest/1", "input_source": "prefix", "weights_source": "seeded",
              "inputs": {"tokens": {"kind": "text"}}, "multi_rank": {"tp": 2},
              "layer_cases": [{"sig": "w1_ctx1024", "regime": "decode", "width": 1, "ctx": 1023, "steps": 7,
                               "seeds": [1], "roles": ["timing", "correctness"]}]}


@pytest.fixture
def env(tmp_path, monkeypatch):
    """(task dir, fakes): a synthetic task, a judge manifest of its mk_ut/ files and every lazily imported module
    replaced; run_static on it has no error."""
    task = str(tmp_path / "task")
    mk = os.path.join(task, "mk_ut")
    os.makedirs(mk)
    for f in U.VENDORED:
        with open(os.path.join(mk, f), "w") as fh:
            fh.write(f"# fake {f}\n" if f.endswith(".py") else "{}\n")
    open(os.path.join(mk, "__init__.py"), "w").close()
    shutil.copyfile(U.TEMPLATE_UNITTEST, os.path.join(task, "unittest.py"))
    with open(os.path.join(task, "layer_hooks.py"), "w") as fh:
        fh.write("def setup(h, meta, rank, world):\n    pass\n")
    fam = {"id": "fam1", "compare": {}}
    _wj(os.path.join(task, "run", "family.json"), fam)
    # the real shape (write_iface.py): J-F5 reads the layer facts under "iface" (OPEN-J5 jf5_iface_view)
    _wj(os.path.join(task, "run", "layer_iface.json"), {"schema": "mk.layer_iface/1", "family": "fam1", "iface": {
        "tp": 2, "norms": 0, "router": None, "kv_fp8": False, "attention_sink": False, "attn_output_gate": False,
        "own_indexer": False, "hash_router": False}})
    for k, v in GOOD_FACTS.items():
        _wj(os.path.join(task, "facts", f"{k}.json"), v)
    _wj(os.path.join(task, "cases.json"), GOOD_CASES)
    os.makedirs(os.path.join(task, "reference_io"))
    man = {"schema": "mk.judge_manifest/1", "files": {f"judge/{f}": _sha(os.path.join(mk, f)) for f in U.VENDORED},
           "families": {"fam1": _sha(os.path.join(task, "run", "family.json"))}}
    mpath = str(tmp_path / "manifest.json")
    _wj(mpath, man)
    meta = {"schema": "mk.layer_meta/1", "tp": 2, "tp_groups": "0+1", "widths": [1], "context_buckets": [1024],
            "phases": ["decode"], "target_callable": "m:C.forward",
            "candidate_bind": {"kind": "rebind", "target": "m:C", "impl_module": "mk_adapter", "impl_attr": "MkC",
                               "file": "kernel_src/mk_adapter.py"},
            "regime": {"framework": "vllm", "cuda_graph": True, "enforce_eager": False, "env": {}, "serve_flags": []},
            "framework": {"name": "vllm", "commit": "abc1234"}, "family": {"id": "fam1", "sha256": man["families"]["fam1"]},
            "hooks": {"module": "layer_hooks.py"}, "judge": {"ut_manifest_sha": _sha(mpath)},
            "ut_mode": "lite", "input_source": "prefix", "tol": 0.02, "random_draws": 8,
            "integrity": {k: "x" for k in U.REQUIRED_PINS},
            "numerics": {"baseline_noise": {"max_rel_err": 0.0, "draw_screen": {"random": {}, "replay": {}, "screened": {}}}}}
    _wj(os.path.join(task, "meta.json"), meta)
    ff, fc, rt = FakeFamily(), FakeControls(), Runtime()
    monkeypatch.setattr(U, "MANIFEST_PATH", mpath)
    monkeypatch.setattr(U, "_family", lambda: ff)
    monkeypatch.setattr(U, "_controls", lambda: fc)
    monkeypatch.setattr(U, "_runtime", rt)
    monkeypatch.setattr(U, "installed_commit", lambda name: ("0.1.0+gabc1234", "abc1234"))
    return types.SimpleNamespace(task=task, meta=meta, fam=ff, ctl=fc, rt=rt, manifest=mpath)


def _static(e, meta=None):
    rep = U.Report()
    U.run_static(e.task, meta or json.load(open(os.path.join(e.task, "meta.json"))), rep, graph=True)
    return rep


def _errs(rep):
    return list(zip(rep.error_gates, rep.errors))


def _one(rep, gate, prefix):
    hits = [(g, t) for g, t in _errs(rep) if g == gate and t.startswith(prefix)]
    assert hits, f"no {gate} error starting {prefix!r} in {_errs(rep)}"
    others = [(g, t) for g, t in _errs(rep) if g != gate]
    assert not others, f"other gates failed too: {others}"


def _set_meta(e, **kw):
    m = copy.deepcopy(e.meta)
    m.update(kw)
    _wj(os.path.join(e.task, "meta.json"), m)
    return m


def test_good_task_passes_static(env):
    rep = _static(env)
    assert rep.errors == [], _errs(rep)


# ---------------------------------------------------------------------------------------------------------------
# one test per static gate
# ---------------------------------------------------------------------------------------------------------------

def test_s1_vendored_file_edited(env):
    with open(os.path.join(env.task, "mk_ut", "compare.py"), "a") as fh:
        fh.write("# edited\n")
    _one(_static(env), "S1", "vendored mk_ut/compare.py differs")


def test_s1_extra_runtime_file_and_launcher(env):
    open(os.path.join(env.task, "mk_ut", "evil.py"), "w").write("x = 1\n")
    _one(_static(env), "S1", "mk_ut/ holds files")
    os.remove(os.path.join(env.task, "mk_ut", "evil.py"))
    with open(os.path.join(env.task, "unittest.py"), "a") as fh:
        fh.write("\n")
    _one(_static(env), "S1", "unittest.py is not the task_template launcher")


def test_s1f_family_pin(env):
    _wj(os.path.join(env.task, "run", "family.json"), {"id": "fam1", "compare": {"x": 1}})
    rep = _static(env)
    assert [g for g in rep.error_gates] == ["S1f", "S1f"], _errs(rep)
    assert rep.errors[0].startswith("run/family.json sha256") and rep.errors[1].startswith("meta.family.sha256")


def test_s11_required_key(env):
    m = _set_meta(env)
    del m["tp_groups"]
    _one(_static(env, m), "S11", "meta.tp_groups missing")


def test_s11_d10_tol_and_draws(env):
    m = _set_meta(env, tol=0.03, random_draws=4)
    rep = _static(env, m)
    assert {g for g in rep.error_gates} == {"S11"}
    assert any(t.startswith("meta.tol 0.03 above the freeze tol FREEZE_TOL") for t in rep.errors)
    assert any(t.startswith("meta.random_draws 4 < RANDOM_DRAWS_LITE") for t in rep.errors)


def test_s11_d10b_module_b_tol_fields(env):
    m = _set_meta(env, numerics=dict(env.meta["numerics"], fresh_tol=0.05))
    _one(_static(env, m), "S11", "meta.numerics.fresh_tol present at freeze")


def test_s11_integrity(env):
    env.rt.mods["integrity"] = types.SimpleNamespace(verify_integrity=lambda t, m, cache=True: ["cases.json: sha"])
    _one(_static(env), "S11", "integrity: cases.json")


def test_judge_options_closed(env):
    ok = {"judge_fix": "t25b/1", "hidden_partial": True, "noise_precheck": True, "witness": "required",
          "per_output_tol": True, "gate_consistency": False, "tv_record": True, "derived_checked": True,
          "optimize_full_gate": True}
    assert _static(env, _set_meta(env, judge_options=ok)).errors == []
    rep = _static(env, _set_meta(env, judge_options={"per_output_tol": True, "relax_tol": True, "witness": "x"}))
    assert rep.error_gates == ["S11", "S11"]
    assert rep.errors[0].startswith("meta.judge_options.relax_tol: not in the closed set")
    assert rep.errors[1].startswith("meta.judge_options.witness 'x' not one of")


def test_s11r_regime(env):
    _one(_static(env, _set_meta(env, doctor_reinit={"rule": "FD-AITER-OFF-REINIT"})), "S11r", "meta.doctor_reinit")
    m = _set_meta(env, freeze_overrides=[{"env": {"A": "1"}}])
    _one(_static(env, m), "S11r", "meta.freeze_overrides applied to the production regime")
    m["regime"] = dict(m["regime"], env={"A": "1"})
    assert _static(env, m).errors == []


def test_s11c_control_strength(env):
    m = _set_meta(env, numerics=dict(env.meta["numerics"], negative_controls={
        "c1": {"min_failing_err": 0.01, "checks": ["eager"]}, "c2": {"min_failing_err": 0.5, "checks": ["eager"]}}))
    _one(_static(env, m), "S11c", "agent negative control c1: min_failing_err=0.01")


def test_s11t_tie_rel(env):
    router = {"module": "mlp.gate", "input_boundary": "mlp", "topk": 8, "bias": None, "scoring": "softmax",
              "n_group": 0, "topk_group": 0, "tie_rel": 0.04}
    m = _set_meta(env, compare={"form": "decoder_residual", "hidden_arg": 1, "residual_arg": 2, "router": router})
    _one(_static(env, m), "S11t", "facts/router_tie.json missing")
    fact = {"schema": "mk.router_tie/1", "router": {k: router[k] for k in U.ROUTER_KEYS}, "dtype": "bfloat16",
            "unit": U.UNIT["bfloat16"], "draws": U.TIE_DRAWS, "quantile": U.TIE_QUANTILE,
            "steps": [{"step": 0, "p999": 0.01}, {"step": 1, "p999": 0.02}], "tie_rel": 0.04}
    _wj(os.path.join(env.task, "facts", "router_tie.json"), fact)
    assert _static(env, m).errors == []
    _wj(os.path.join(env.task, "facts", "router_tie.json"), dict(fact, steps=[{"step": 0, "p999": 0.01}]))
    _one(_static(env, m), "S11t", "meta.compare.router.tie_rel 0.04 != 2 x max p999")


def test_s12_framework(env, monkeypatch):
    monkeypatch.setattr(U, "installed_commit", lambda name: ("0.2+gdeadbee", "deadbee"))
    _one(_static(env), "S12", "task frozen on vllm abc1234")


def test_s13h_hooks_lint(env):
    env.fam.lint = ["hooks: missing entry setup"]
    _one(_static(env), "S13h", "hooks: missing entry setup")


def test_s13h_state_guard(env):
    m = _set_meta(env, compare={"form": "decoder_residual", "router": {"topk": 2, "state_guard": 1}})
    _one(_static(env, m), "S13h", "state guard: meta.compare.router.state_guard is declared")


def test_s14_manifest_coverage(env):
    _one(_static(env, _set_meta(env, context_buckets=[1024, 4096])), "S14",
         "UT-lite facts: facts/workload.json: no run at context bucket")
    _wj(os.path.join(env.task, "facts", "workload.json"), {"runs": [{"ctx": 1024}, {"ctx": 4096}]})
    _one(_static(env, _set_meta(env, context_buckets=[1024, 4096])), "S14",
         "UT-lite manifest: no deployment case at width 1, context bucket 4096")


def test_s14_facts_missing(env):
    os.remove(os.path.join(env.task, "facts", "kv.json"))
    _one(_static(env), "S14", "UT-lite facts: facts/kv.json missing")


def test_s14_activation_dump(env):
    open(os.path.join(env.task, "reference_io", "rank0.pt"), "wb").write(b"x")
    _one(_static(env), "S14", "UT-lite task holds an activation dump")


def test_s14_topk_out_family(env):
    _wj(os.path.join(env.task, "run", "family.json"), {"id": "fam1", "compare": {"topk_out": True}})
    man = json.load(open(env.manifest))
    man["families"]["fam1"] = _sha(os.path.join(env.task, "run", "family.json"))
    _wj(env.manifest, man)
    m = _set_meta(env, family={"id": "fam1", "sha256": man["families"]["fam1"]}, judge={"ut_manifest_sha": _sha(env.manifest)})
    _one(_static(env, m), "S14", "returned top-k: the family declares compare.topk_out")


def test_s14m_mt_without_judge_model(env, monkeypatch, tmp_path):
    monkeypatch.setattr(U, "MT_PATH", str(tmp_path / "no_mt_cases.py"))
    monkeypatch.delitem(sys.modules, "_mk_mt_cases", raising=False)
    man = copy.deepcopy(GOOD_CASES)
    man["layer_cases"].append({"sig": "w4_ctx1024_mix", "regime": "decode", "width": 4, "ctx_list": [1024] * 4,
                               "steps": 4, "seeds": [9], "roles": ["correctness"]})
    _wj(os.path.join(env.task, "cases.json"), man)
    rep = _static(env)
    assert "S14m" in rep.error_gates and all(g in ("S14", "S14m") for g in rep.error_gates), _errs(rep)
    assert any(t.startswith("MT: this judge has no mt_cases.py") for t in rep.errors)


def test_s14m_mt_old_model(env, monkeypatch, old_tree):
    monkeypatch.setattr(U, "MT_PATH", os.path.join(old_tree, "kernel_workflow/layer/scripts/mt_cases.py"))
    monkeypatch.delitem(sys.modules, "_mk_mt_cases", raising=False)
    man = copy.deepcopy(GOOD_CASES)
    man["layer_cases"].append({"sig": "w4_ctx1024_mix", "regime": "decode", "width": 4, "ctx_list": [1024] * 4,
                               "steps": 4, "seeds": [9], "roles": ["correctness"]})
    _wj(os.path.join(env.task, "cases.json"), man)
    rep = _static(env)
    assert any(g == "S14m" and t.startswith("MT: the manifest has MT cases") for g, t in _errs(rep)), _errs(rep)


def test_s15_task_controls(env):
    env.ctl.static_errors = ["task control negate_x: unknown checks ['eagre']; a control can name only [...]"]
    _one(_static(env), "S15", "task control negate_x: unknown checks")


def test_jf_static_family(env):
    env.fam.static = ["J-F1: meta.phases ['target_verify'] not in phases_supported ['decode']"]
    _one(_static(env), "J-F1", "J-F1: meta.phases")


def test_p1_preflight_record(env):
    _wj(os.path.join(env.task, "facts", "capture_summary.json"), {})
    _one(_static(env), "P1", "facts/capture_summary.json: no preflight record")
    _wj(os.path.join(env.task, "facts", "capture_summary.json"), {"preflight": {"skipped": "TP 1 vehicle"}})
    assert _static(env).errors == []
    rows = [{"rank": 0, "step": 0, "inputs_identical": True, "in_nrm": 0.0, "out_max": 0.5, "out_nrm": 0.1}]
    _wj(os.path.join(env.task, "facts", "capture_summary.json"), {"preflight": {"ok": True, "rows": rows, "tol": 0.02}})
    _one(_static(env), "P1", "preflight recorded ok but its rows fail the rule")


# ---------------------------------------------------------------------------------------------------------------
# verify(): static error skips the GPU, GPU gate order with fake runners
# ---------------------------------------------------------------------------------------------------------------

def test_static_error_skips_gpu(env, monkeypatch):
    env.fam.lint = ["hooks: forbidden import of ut_gates at layer_hooks.py:1"]

    def boom(*a, **k):
        raise AssertionError("run_gpu must not run after a static error")
    monkeypatch.setattr(U, "run_gpu", boom)
    body = U.verify(env.task, gpu_ids="0,1")
    assert body["ok"] is False and body["no_verdict"] is False
    assert [p["gate"] for p in body["problems"]] == ["S13h", "static"]
    assert body["problems"][1]["text"] == "static checks failed; GPU checks not run"
    assert body["compat"]["freeze_verify_line"] == "FREEZE_VERIFY: FAIL (2 errors)"


class _Fut:
    def __init__(self, exc=None):
        self.exc = exc

    def result(self):
        if self.exc:
            raise self.exc


class FakePool:
    def __init__(self, ev, label, fail=None, got=None):
        self.ev, self.label, self.fail, self.got, self.profile, self.dir = ev, label, fail, got, {"label": label}, None

    def submit(self, mode, **kw):
        self.ev.append(("submit", self.label))

    def collect(self):
        self.ev.append(("collect", self.label))
        if self.fail:
            raise self.fail
        return self.got or {}

    def close(self, kill=False):
        pass


def _good_report(nb=1):
    case = {"case": "c", "correct": True, "max_rel_err": 0.0}
    sec = {"eager": [case] * nb, "random": [case] * nb, "sequence": [case] * 2, "graph_replay": [case],
           "independence": "ok", "kv_format": "bf16"}
    return {"rank0": copy.deepcopy(sec), "rank1": copy.deepcopy(sec)}


def _fake_gpu(env, ev, *, noise=0.0, fails=None, per_case=None, merge=None, repro=None):
    tp = 2

    def build(task, *, force=False, timeout=3600, cache_to=None, widen=True):
        ev.append(("R1 build", ("widen",) if widen is False else ()))
        return {"ok": True, "built": True, "key": "k"}

    def repro_(task, timeout=3600, widen=True):
        ev.append(("R3 repro",))
        return repro or {"ok": True, "identical_ranks": [0, 1], "differing_ranks": []}

    env.rt.mods["synth_ref"] = types.SimpleNamespace(GENERATOR_VERSION="2", STAT_BAND=8.0, build=build, repro=repro_,
                                                     cached=lambda task, meta, r: {"steps": []})
    fails = fails or {}

    class RankPool(FakePool):
        def __init__(self, task, overlay, label="", timeout=0):
            ev.append(("spawn", label))
            super().__init__(ev, label, fail=fails.get(label))

    def run_correctness(task, meta, base, cand, pools):
        ev.append(("run_correctness",))
        return True, None, _good_report(), {"max_rel_err": noise, "draw_screen": {"random": {}, "replay": {},
                                                                                     "screened": {}}}

    def measure_legs(task, meta, base, cand, pools, **kw):
        ev.append(("measure_legs", kw.get("mode")))
        return (per_case if per_case is not None else
                [{"sig": "w1_ctx1024", "speedup": 1.0, "rank_ms": {"baseline": [1.0, 1.0]}}],
                {"w1_ctx1024": {"baseline": {"primed": True}, "current": {"primed": True}, "cache_mode": "read-evict"}})

    env.rt.mods["rank_exec"] = types.SimpleNamespace(
        blob_prefix=lambda task: "/blob", pool_parallel=lambda meta, default=8: default,
        CORRECTNESS_POOLS=("native", "native_refs", "candidate"), TIMING_MODES=("candidate", "stub"),
        start_legs=lambda task, meta: (ev.append(("start_legs",)) or ("h", "/base", "/cand", _Fut())),
        check_legs_async=lambda h, task, base, ov, meta: _Fut(), RankPool=RankPool,
        open_pools=lambda task, specs, timeout=0, **kw: (ev.append(("R7 open_pools",)) or
                                                          {n: FakePool(ev, n) for n in ("native", "native_refs", "candidate")}),
        correctness_specs=lambda b, c: {}, close_pools=lambda pools, kill=False: None,
        run_correctness=run_correctness,
        merge_correct=merge or (lambda got: (False, None, {"rank1": {"eager": [{"case": "c", "correct": False,
                                                                                  "max_rel_err": 0.5}]}})),
        measure_legs=measure_legs, is_oom=lambda exc: "out of memory" in str(exc))


def test_gpu_gate_order_with_fake_runner(env, monkeypatch):
    ev = []
    _fake_gpu(env, ev, fails={"ctl_skip_kv_write": RuntimeError("pool ctl_skip_kv_write: rank 1 died")},
              per_case=[{"sig": "w1_ctx1024", "speedup": 1.3, "rank_ms": {"baseline": [1.0, 1.0]}}])
    calls = []
    monkeypatch.setattr(U, "check_reference_io", lambda task, meta, rep, **kw: calls.append(("R4", rep.gate)))
    monkeypatch.setattr(U, "topk_reference_problems", lambda ref, decl: calls.append(("R5",)) or [])
    env.ctl.categories = ["J-F5: required category norm has no caught control"]
    body = U.verify(env.task, gpu_ids="4,5")
    gates = [p["gate"] for p in body["problems"]]
    texts = [p["text"] for p in body["problems"]]
    assert gates == ["R12", "R12", "J-F5", "R16-R19", "R21"], body["problems"]
    assert texts[0].startswith("control scale_out: a wrong candidate PASSED")
    assert texts[1].startswith("control skip_kv_write: control could not run: RuntimeError")
    assert texts[3].startswith("timing w1_ctx1024: stub speedup 1.3 outside [0.9, 1.1]")
    assert texts[4].startswith("unrun controls ['control skip_kv_write']")
    assert body["ok"] is False and body["no_verdict"] is False
    order = [e[0] for e in ev]
    assert order.index("R1 build") < order.index("R3 repro") < order.index("start_legs") \
        < order.index("R7 open_pools") < order.index("run_correctness") < order.index("measure_legs")
    assert ("R1 build", ("widen",)) in ev                  # the caller holds the group: never widened again
    assert ("measure_legs", "stub") in ev                  # timing always on, stub mode
    assert calls[0] == ("R4", "R4") and ("R5",) in calls
    assert ("record", "verdict") not in env.ctl.calls      # unrun controls: nothing recorded
    assert body["measures"]["recorded_negative_controls"] == {}
    assert os.environ.get("HIP_VISIBLE_DEVICES") != "4,5"  # restored


# OPEN-J5 (MKREJUDGE3-2): J-F5 through the production path (verify -> run_gpu -> _run_legs) with the REAL
# controls.category_problems / family.eval_expr and the real run/layer_iface.json shape ({..., "iface": {tp, ...}}).
J5_FAMILY = {"id": "fam1", "compare": {}, "negative_controls": {"required_categories": [
    {"category": "tp_allreduce", "when": "iface.tp > 1"}, {"category": "norm", "when": "iface.norms >= 1"},
    {"category": "router", "when": "iface.router != null"},
    {"category": "topk_out", "when": "iface.outputs.topk_indices is not null"}], "controls": []}}
J5_INNER = {"tp": 2, "norms": 2, "router": None, "kv_fp8": False, "attention_sink": False, "attn_output_gate": False,
            "own_indexer": False, "hash_router": False}


def _j5_task(env, monkeypatch, layer_iface, family=None, **meta_kw):
    import controls as CT
    _wj(os.path.join(env.task, "run", "family.json"), family or J5_FAMILY)
    man = json.load(open(env.manifest))
    man["families"]["fam1"] = _sha(os.path.join(env.task, "run", "family.json"))
    _wj(env.manifest, man)
    _set_meta(env, family={"id": "fam1", "sha256": man["families"]["fam1"]},
              judge={"ut_manifest_sha": _sha(env.manifest)}, **meta_kw)
    if layer_iface is None:
        os.remove(os.path.join(env.task, "run", "layer_iface.json"))
    else:
        _wj(os.path.join(env.task, "run", "layer_iface.json"), layer_iface)
    monkeypatch.setattr(env.ctl, "category_problems", CT.category_problems)   # the real J-F5 rule
    _fake_gpu(env, [])
    monkeypatch.setattr(U, "check_reference_io", lambda task, meta, rep, **kw: None)
    monkeypatch.setattr(U, "topk_reference_problems", lambda ref, decl: [])
    body = U.verify(env.task, gpu_ids="0,1")
    assert body["no_verdict"] is False, body["problems"]
    return [p["text"] for p in body["problems"] if p["gate"] == "J-F5"]


def _layer_iface(inner=J5_INNER, **top):
    d = {"schema": "mk.layer_iface/1", "family": "fam1", "layer": {"index": 1}, "inputs": {}, "pools": [],
         "outputs": [{"name": "out", "shape": [1]}], "compare": {}, "refusals_checked": [], **top}
    if inner is not None:
        d["iface"] = dict(inner)
    return d


def test_jf5_iface_conditions_read_layer_iface_iface(env, monkeypatch):
    """iface.tp / iface.norms live under layer_iface["iface"]: tp 2 and 2 norms with no caught control must fail
    J-F5 for tp_allreduce and norm (before the fix the whole file was the root: both evaluated null, never required)."""
    texts = _j5_task(env, monkeypatch, _layer_iface())
    cats = sorted(t.split(":")[0] for t in texts)
    assert cats == ["category norm", "category tp_allreduce"], texts
    assert all("no caught control" in t for t in texts), texts


def test_jf5_iface_conditions_hold_false_and_top_level_paths(env, monkeypatch):
    """tp 1, no norms: nothing required; a top-level path (iface.outputs.topk_indices, sglang_dsa_decoder) is still
    seen through the same root (the view overlays layer_iface["iface"] on the top level, it does not replace it)."""
    # (MKMTP: iface.tp must equal meta.tp 2 now, so "tp_allreduce does not hold" is shown with a family whose tp
    # condition reads tp > 2; the norm condition holds false with norms 0)
    fam = json.loads(json.dumps(J5_FAMILY))
    fam["negative_controls"]["required_categories"][0]["when"] = "iface.tp > 2"
    inner = dict(J5_INNER, tp=2, norms=0)
    assert _j5_task(env, monkeypatch, _layer_iface(inner), family=fam) == []
    li = _layer_iface(inner, outputs=[{"name": "out"}, {"name": "topk_indices"}])
    texts = _j5_task(env, monkeypatch, li, family=fam)
    assert [t.split(":")[0] for t in texts] == ["category topk_out"], texts


@pytest.mark.parametrize("layer_iface", [None, _layer_iface(None), _layer_iface({k: v for k, v in J5_INNER.items()
                                                                                if k != "tp"}),
                                         _layer_iface(J5_INNER, tp=1)])
def test_jf5_iface_legacy_shapes_fail_closed(env, monkeypatch, layer_iface):
    """No run/layer_iface.json, no "iface" object, a missing iface key, or an iface key also at the top level: J-F5
    cannot read the conditions -> a J-F5 error (never the looser null reading)."""
    texts = _j5_task(env, monkeypatch, layer_iface)
    assert any(t.startswith("run/layer_iface.json") for t in texts), texts


@pytest.mark.parametrize("bad", [{"tp": 1}, {"tp": None}, {"tp": True}, {"norms": None}, {"norms": -1},
                                 {"norms": "2"}, {"router": "x"}, {"kv_fp8": "true"}, {"attention_sink": None}])
def test_jf5_iface_values_checked(env, monkeypatch, bad):
    """MKMTP review F2: iface.tp must be meta.tp (tp 1 / null would hide tp_allreduce), every IFACE_KEYS value has
    its type (int tp / norms >= 0, router object or null, the flags booleans): a wrong value is a J-F5 error, never a
    category that silently stops being required."""
    texts = _j5_task(env, monkeypatch, _layer_iface(dict(J5_INNER, **bad)))
    key = next(iter(bad))
    assert any(t.startswith("run/layer_iface.json") and f"iface.{key}" in t for t in texts), texts


def test_jf5_cfg_rooted_conditions_see_the_model_config(env, monkeypatch):
    """MKMTP review F1: a required category whose `when` reads the model config (dsv4 `compress_ratio == 4`, root
    cfg / compress_ratio / index_topk) gets J-F5's full family env (family.family_env with load_cfg): before, J-F5's
    env had no cfg, so `compress_ratio == 4` was never true and index_topk never required."""
    fam = dict(J5_FAMILY, negative_controls={"required_categories": [
        {"category": "index_topk", "when": "compress_ratio == 4"}], "controls": []})
    _wj(os.path.join(env.task, "facts", "model_config.json"), {"compress_ratios": [0, 4, 128]})
    texts = _j5_task(env, monkeypatch, _layer_iface(dict(J5_INNER, tp=2, norms=0), layer={"index": 1}), family=fam,
                     representative_index=1)
    assert [t.split(":")[0] for t in texts] == ["category index_topk"], texts
    _wj(os.path.join(env.task, "facts", "model_config.json"), {"compress_ratios": [0, 128, 4]})
    assert _j5_task(env, monkeypatch, _layer_iface(dict(J5_INNER, tp=2, norms=0), layer={"index": 1}), family=fam,
                    representative_index=1) == []


def test_jf5_iface_fields_only_in_required_category_whens():
    """Only J-F5 evaluates with jf5_iface_view; family.family_env (J-F0 / J-F6 / J-F10 / facts_required) and U-L1's
    custom-control `when` still see the whole layer_iface.json (family.py is VENDORED: not changed by OPEN-J5). So a
    family may name iface.<IFACE_KEYS> only in negative_controls.required_categories[].when; elsewhere it would read
    null (the OPEN-J5 mistake again)."""
    import re as _re
    pat = _re.compile(r"\biface\.(" + "|".join(U.IFACE_KEYS) + r")\b")
    fdir = os.path.join(LAYER, "families")
    bad, seen = [], 0

    def walk(o, path):
        nonlocal seen
        if isinstance(o, dict):
            for k, v in o.items():
                if not str(k).startswith("_"):
                    walk(v, path + [k])
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, path + [i])
        elif isinstance(o, str) and pat.search(o):
            seen += 1
            if not (len(path) == 5 and path[1:3] == ["negative_controls", "required_categories"] and path[4] == "when"):
                bad.append((path, o))
    for f in sorted(os.listdir(fdir)):
        if f.endswith(".json") and f != "family.schema.json":
            walk(json.load(open(os.path.join(fdir, f))), [f])
    assert seen and not bad, bad


def test_gpu_noise_failure_stops_before_controls(env, monkeypatch):
    ev = []
    _fake_gpu(env, ev, noise=0.01)
    monkeypatch.setattr(U, "check_reference_io", lambda task, meta, rep, **kw: None)
    body = U.verify(env.task, gpu_ids="0,1")
    assert [p["gate"] for p in body["problems"]] == ["R8", "R10/R11"], body["problems"]
    assert body["problems"][0]["text"].startswith("native run-to-run noise 0.01 > 0.1 * tol=0.02")
    assert body["problems"][1]["text"].startswith("stub (== native) does not pass CORRECTNESS")
    assert not any(e[0] == "measure_legs" for e in ev) and not any(e[0] == "submit" for e in ev)


def test_gpu_verdict_record_and_caught_set(env, monkeypatch):
    ev = []
    _fake_gpu(env, ev)
    monkeypatch.setattr(U, "check_reference_io", lambda task, meta, rep, **kw: None)
    env.ctl.default_controls = lambda task, meta: ["noop"]
    env.ctl.recorded = {"c1": {"min_failing_err": 0.3}}
    env.ctl.same = ["control c2 caught at freeze (meta record) but not in this verify"]
    _set_meta(env, numerics=dict(env.meta["numerics"], negative_controls={"c1": {"min_failing_err": 0.3},
                                                                           "c2": {"min_failing_err": 0.4}}))
    meta_before = open(os.path.join(env.task, "meta.json")).read()
    body = U.verify(env.task, gpu_ids="0,1")
    assert open(os.path.join(env.task, "meta.json")).read() == meta_before        # U-D11: never writes meta
    assert ("record", "verdict") in env.ctl.calls
    assert [(p["gate"], p["text"][:17]) for p in body["problems"]] == [("R12", "verify caught set")]
    assert body["measures"]["recorded_negative_controls"] == {"c1": {"min_failing_err": 0.3}}


def test_control_leg_incomplete_is_never_caught(env, monkeypatch, tmp_path):
    """G-6: a control leg that ended without a CORRECTNESS line (incomplete) is FAIL, never caught, and never a
    no_verdict; judged by the real judge/controls.py when it exists."""
    real = os.path.join(JUDGE, "controls.py")
    if not os.path.isfile(real):
        pytest.skip("judge/controls.py not written yet (another work package)")
    C = U._load("controls", real)
    good, summary = C.eval_control("scale_out", None, "rank1: no CORRECTNESS line", {}, 2, True)
    assert good is False and "incomplete" in summary["why"]
    good, summary = C.eval_task_control("t", {"checks": ["eager"]}, None, "no CORRECTNESS line", {})
    assert good is False and "incomplete" in summary["why"]
    rep = U.Report()
    rep.gate = "R12"
    rep.err(f"control scale_out: {summary['why']}")
    assert U.classify_no_verdict(rep, "") == (False, None)


def test_statistical_repro_warns(env, monkeypatch):
    ev = []
    st = {"ok": True, "band": 1.05, "max_rms_ratio": 1.01, "ranks": {"0": {"args_identical_steps": 3, "steps": 4}}}
    _fake_gpu(env, ev, repro={"ok": False, "identical_ranks": [], "differing_ranks": [0, 1],
                              "tensor_diff": ["steps.0.out"], "statistical": st})
    monkeypatch.setattr(U, "check_reference_io", lambda task, meta, rep, **kw: None)
    env.ctl.default_controls = lambda task, meta: ["noop"]
    body = U.verify(env.task, gpu_ids="0,1")
    assert body["problems"] == [] and body["ok"] is True, body["problems"]
    w = [x for x in body["warnings"] if x["gate"] == "R3"]
    assert w and w[0]["text"].startswith("UT-lite prefix: two generations are not byte-identical")
    assert body["measures"]["ut_lite_gpu"]["repro"]["mode"] == "statistical"
    st2 = dict(st, ok=False)
    _fake_gpu(env, ev, repro={"ok": False, "differing_ranks": [1], "tensor_diff": [], "statistical": st2})
    body = U.verify(env.task, gpu_ids="0,1")
    assert body["problems"][0]["gate"] == "R3"
    assert body["problems"][0]["text"].startswith("UT-lite: two generations of the live reference differ")


def test_fwd_exc_pool_failure_rerun_once(env, monkeypatch):
    """G-2: a control pool failing on a layer forward exception is re-run once alone (warning); a stale-slot marker
    never is."""
    ev = []
    err = RuntimeError("pool ctl_noop: rank 0: [forward_exc_guard] layer forward raised ValueError: x")
    _fake_gpu(env, ev, fails={"ctl_noop": err}, merge=lambda got: (True, None, _good_report()))
    monkeypatch.setattr(U, "check_reference_io", lambda task, meta, rep, **kw: None)
    env.ctl.default_controls = lambda task, meta: ["noop"]
    body = U.verify(env.task, gpu_ids="0,1")
    assert [e for e in ev if e == ("spawn", "ctl_noop")] == [("spawn", "ctl_noop")] * 2
    assert any(w["text"].startswith("control pools ['ctl_noop'] were disturbed by a layer forward exception")
               for w in body["warnings"])
    assert "[GLM-I13" in body["problems"][0]["text"]
    assert U._ctl_fwd_exc(RuntimeError("[forward_exc_guard] stale slot ... [forward_exc_guard] pool tainted")) == ("", None)


def test_kv_format_d17(env, monkeypatch):
    meta = env.meta
    assert U.kv_format_problems("bf16", env.task, meta) == []
    p = U.kv_format_problems("fp8_e4m3fnuz", env.task, meta)
    assert p and p[0].startswith("kv_format 'fp8_e4m3fnuz' for cache model.layers.1.attn != its captured value_format")
    assert U.kv_format_problems(None, env.task, meta)[0].startswith("kv_format not reported")
    assert U.kv_format_problems({"model.layers.7.attn": "bf16"}, env.task, meta) == []    # layer-relative match
    ev = []
    _fake_gpu(env, ev)
    rc = env.rt.mods["rank_exec"].run_correctness

    def fp8_report(*a, **k):
        ok, inc, rep, noise = rc(*a, **k)
        rep["rank1"]["kv_format"] = "fp8_e4m3fnuz"
        return ok, inc, rep, noise
    env.rt.mods["rank_exec"].run_correctness = fp8_report
    monkeypatch.setattr(U, "check_reference_io", lambda task, meta, rep, **kw: None)
    body = U.verify(env.task, gpu_ids="0,1")
    assert body["problems"][0]["gate"] == "R4" and body["problems"][0]["text"].startswith("kv_format 'fp8_e4m3fnuz'")


@pytest.mark.parametrize("row,fmt", [("T11", {"model.layers.3.self_attn.attn": "bf16",
                                              "model.layers.3.self_attn.indexer.k_cache": "bytes:uint8"}),
                                     ("T15", "bf16"), ("T13", "bf16")])
def test_kv_format_d17_old_rows(row, fmt):
    """The formats the OLD harnesses judged these rows in (cases_vllm per-cache / cases_sglang k_buffer) pass D-17."""
    task = os.path.join(FIX, "old_tasks", row)
    assert U.kv_format_problems(fmt, task, json.load(open(os.path.join(task, "meta.json")))) == []


def test_hidden_partial_g5(env):
    torch = pytest.importorskip("torch")
    cmp = {"form": "decoder_residual", "hidden_arg": 0, "residual_arg": 1}
    r = torch.ones(2, 4)
    refs = [{"steps": [{"args": [torch.full((2, 4), float(k)), r]}]} for k in range(2)]
    meta = dict(tp=2, compare=cmp, judge_options={"judge_fix": "t25b/1"})
    rep = U.Report()
    U.check_hidden_partial(meta, refs, rep)
    assert rep.info["hidden_partial"]["detected"] is True
    assert rep.errors and rep.errors[0].startswith("hidden_partial detection True") and U.gate_of(rep.errors[0]) == "R4"
    rep = U.Report()
    U.check_hidden_partial(dict(meta, judge_options={"judge_fix": "t25b/1", "hidden_partial": True}), refs, rep)
    assert rep.errors == []


# ---------------------------------------------------------------------------------------------------------------
# closed no_verdict list, smoke verdict
# ---------------------------------------------------------------------------------------------------------------

def _rep(*errors):
    rep = U.Report()
    for e in errors:
        rep.err(e)
    return rep


def test_timing_contended_is_no_verdict():
    rep = U.Report()
    U.eval_timing([{"sig": "w1_ctx1024", "speedup": 1.4, "timing_status": "contended", "rank_ms": {}}], {},
                  {"tp": 1, "widths": [1], "context_buckets": [1024]}, rep)
    assert rep.errors and rep.errors[0].startswith("timing contended: w1_ctx1024")
    assert U.classify_no_verdict(rep, "") == (True, "timing contended (rerun on a quiet host)")
    body = U.verdict_body(rep)
    assert body["no_verdict"] is True and body["ok"] is False
    rep.err("timing w4_ctx1024: stub speedup 0.5 outside [0.9, 1.1]")
    assert U.classify_no_verdict(rep, "")[0] is False


def test_classify_no_verdict_closed_list():
    lock = "ERROR: Failed to acquire GPU 3 lock after 1200s\n"
    assert U.classify_no_verdict(None, lock)[0] is True
    assert U.classify_no_verdict(None, lock + "MKUT_JUDGE: start\n")[0] is False
    assert U.classify_no_verdict(None, lock + "FREEZE_VERIFY: FAIL (1 errors)\n")[0] is False
    nv, why = U.classify_no_verdict(_rep("UT-lite: the live reference could not be generated: RuntimeError: "
                                         "SYNTH_REF_TIMEOUT: elapsed 3601 s, limit 3600 s: ..."), "")
    assert nv and why.startswith("SYNTH_REF_TIMEOUT:")
    ds = "correctness pools could not be set up (retried alone after an out of memory): RuntimeError('oom') [DS-I6: x]"
    assert U.classify_no_verdict(_rep(ds), "")[0] is True
    assert U.classify_no_verdict(_rep("correctness pools could not be set up: RuntimeError('oom')"), "")[0] is False
    ctl = "control scale_out: control could not run: RuntimeError('oom') [DS-I6: control pool ctl_scale_out ...]"
    assert U.classify_no_verdict(_rep(ctl, "unrun controls ['control scale_out']: ..."), "")[0] is True
    nccl = "stub correctness incomplete: rank 1 died: [rank log digest] NCCL watchdog heartbeat timeout; SIGABRT"
    assert U.classify_no_verdict(_rep(nccl), "")[0] is True
    assert U.classify_no_verdict(_rep(nccl + "\nTraceback (most recent call last):\n ValueError: x"), "")[0] is False
    assert U.classify_no_verdict(_rep(nccl + " torch.OutOfMemoryError: HIP out of memory"), "")[0] is False
    assert U.classify_no_verdict(_rep(ds, "timing contended: w1"), "")[0] is False      # mixed classes: a verdict
    assert U.classify_no_verdict(_rep("native run-to-run noise 0.01 > 0.1 * tol=0.02"), "")[0] is False
    assert U.classify_no_verdict(U.Report(), "")[0] is False


SMOKE_OK = ("CORRECTNESS: PASS\ncase w1_ctx1024: base=1.0 cand=1.0 speedup=1.01\n"
            'GEAK_TIMING_RECEIPT: {"all_primed": true}\nBASELINE_NOISE: {"max_rel_err": 0.001}\n')


def test_smoke_verdict_pass():
    assert U.smoke_verdict(SMOKE_OK, 0.02) == (True, "")


def test_smoke_verdict_failures():
    ok, why = U.smoke_verdict(SMOKE_OK.replace("CORRECTNESS: PASS", "UT_HARNESS_INCOMPLETE: rank1 died"), 0.02)
    assert not ok and why.startswith("UT_HARNESS_INCOMPLETE: rank1 died")
    ok, why = U.smoke_verdict(SMOKE_OK.replace("speedup=1.01", "speedup=1.3 timing=contended pair_ratios=[1.3]"), 0.02)
    assert not ok and "timing contended" in why and "[1.3]" in why
    ok, why = U.smoke_verdict(SMOKE_OK.replace("0.001", "0.0021"), 0.02)
    assert not ok and why.startswith("BASELINE_NOISE max_rel_err 0.0021 is not well below tol 0.02")
    assert "BASELINE_NOISE_HINT" not in why
    assert U.smoke_verdict(SMOKE_OK.replace("0.001", "0.002"), 0.02)[0] is True        # == tol/10 passes (OLD)
    ok, why = U.smoke_verdict(SMOKE_OK.replace('"all_primed": true', '"all_primed": false'), 0.02)
    assert not ok and "GEAK_TIMING_RECEIPT" in why
    assert U.baseline_noise(SMOKE_OK) == {"max_rel_err": 0.001}


# ---------------------------------------------------------------------------------------------------------------
# regression map and the copied OLD frozen tasks
# ---------------------------------------------------------------------------------------------------------------

def _old_texts():
    out = []
    for row in OLD_ROWS:
        rep = json.load(open(os.path.join(FIX, "old_tasks", row, "old_verify_report.json")))
        out += rep.get("errors") or []
        out += rep.get("warnings") or []
    out += [t["text"] for t in json.load(open(os.path.join(FIX, "ut_gates", "old_report_texts.json")))["texts"]]
    return out


OLD_TEXT_GATES = {   # OLD verify_freeze texts (from its source) and the gate each belongs to
    "vendored mp_harness.py differs from /x (edited, or vendored from another version)": "S1",
    "unittest.py is not the task_scaffold shim": "S1",
    "meta.tp missing": "S11",
    "meta.tol (or numerics.layer_tol) is not a finite positive number": "S11",
    "tol=0.2 is loose for a layer oracle": "S11",
    "meta.integrity does not pin facts": "S11",
    "integrity: cases.py: missing": "S11",
    "agent negative control c: min_failing_err=0.01 does not clear tol=0.02": "S11c",
    "3 task negative controls (controls/ or meta.numerics.negative_controls; role asks for 4)": "S11c",
    "meta.freeze_overrides [] is not a non-empty list of override records": "S11r",
    "SPEC_LEGACY_LM_REGIME: the public GEAK meta.deploy_regime differs": "S11r",
    "framework vllm is not installed here": "S12",
    "task frozen on vllm 5d35 but 0.1 is installed: the oracle is for another build": "S12",
    "cases.py has no top-level setup()": "S13h",
    "state guard: cases.py does not carry the state guard verbatim": "S13h",
    "UT-lite facts: facts/kv.json missing or not json": "S14",
    "UT-lite manifest: no deployment case at width 1, context bucket 1024": "S14",
    "pruned checkpoint vs facts/checkpoint.json: shard x missing": "S14",
    "MT: the manifest has MT cases": "S14m",
    "task control x: not listed in controls.json": "S15",
    "UT-lite: the live reference could not be generated: boom": "R1",
    "UT-lite: two generations of the live reference differ (ranks [1]": "R3",
    "rank1 step 3: no KV window pages": "R4",
    "live reference steps per rank differ or are zero: [3, 4]": "R4",
    "index sets: meta.index_sets {} != the declaration": "R4",
    "live reference rank 0: returned top-k: step 0: topk_out rows are not canonical": "R5",
    "legs: candidate leg equals baseline": "R6",
    "correctness pools could not be set up: RuntimeError('x')": "R7",
    "native run-to-run noise 0.01 > 0.1 * tol=0.02": "R8",
    "BASELINE_NOISE not finite: None": "R8",
    "native draw screen differs from the one recorded at freeze": "R9",
    "rank0: stub fails eager case 'w1' (0.5)": "R10/R11",
    "rank1: eager has 1 value cases, need >= 2": "R10/R11",
    "stub (== native) max_rel_err 0.01 > 0.1 * tol (x): the checks are noisier than tol allows": "R10/R11",
    "stub correctness incomplete: x": "R10/R11",
    "control scale_out: a wrong candidate PASSED: the unittest cannot see this bug": "R12",
    "task control negate_x: failure not seen by ['eager'] (the checks controls.json names)": "R12",
    "no timing case for width 1 x context 1024 (sigs [])": "R16-R19",
    "timing contended: w1_ctx1024: stub speedup 1.3 outside [0.9, 1.1]": "R16-R19",
    "timing w1_ctx1024: baseline leg not primed": "R16-R19",
    "--record: nothing recorded, meta.json untouched: ['control x'] could not run": "R21",
}


def test_regress_map_covers_old_texts():
    texts = _old_texts()
    assert texts
    for t in texts:
        assert U.gate_of(t) is not None, f"OLD text maps to no gate: {t[:160]}"
    want = {"UT-lite prefix: two generations": "R3", "framework_src": "S12", "layer output differs across": "R4"}
    for t in texts:
        for p, g in want.items():
            if t.startswith(p):
                assert U.gate_of(t) == g, (t[:80], U.gate_of(t))
    for t, g in OLD_TEXT_GATES.items():
        assert U.gate_of(t) == g, (t, U.gate_of(t), g)


@pytest.fixture
def old_mt(monkeypatch, old_tree):
    monkeypatch.setattr(U, "MT_PATH", os.path.join(old_tree, "kernel_workflow/layer/scripts/mt_cases.py"))
    monkeypatch.delitem(sys.modules, "_mk_mt_cases", raising=False)
    return old_tree


@pytest.mark.parametrize("row", OLD_ROWS)
def test_old_frozen_tasks_moved_bodies(row, old_mt):
    """Moved bodies on the copied OLD frozen_verified tasks (MT model from the OLD tree): 0 errors, as OLD."""
    task = os.path.join(FIX, "old_tasks", row)
    meta = json.load(open(os.path.join(task, "meta.json")))
    old = json.load(open(os.path.join(task, "old_verify_report.json")))
    assert old["ok"] is True
    assert U.manifest_problems(task, meta) == []
    assert U.facts_check(task, meta) == []
    rep = U.Report()
    for fn in (lambda r: U.check_regime_records(task, meta, r),
               lambda r: U.eval_noise(old["baseline_noise"], meta, r, U.NOISE_RATIO),
               lambda r: U.check_draw_screen(old["baseline_noise"], meta, r),
               lambda r: U.eval_timing(old["timing"], {}, meta, r, task=task)):
        fn(rep)
    assert rep.errors == [], rep.errors
    assert U.judge_options_problems(meta) == []


def test_old_frozen_task_control_strengths(monkeypatch):
    monkeypatch.setattr(U, "_controls", lambda: FakeControls())
    for row in OLD_ROWS:
        task = os.path.join(FIX, "old_tasks", row)
        meta = json.load(open(os.path.join(task, "meta.json")))
        rep = U.Report()
        U.check_control_strengths(task, meta, rep)
        assert rep.errors == [], (row, rep.errors)


def test_old_frozen_tasks_fail_new_rules_loudly(monkeypatch):
    """The OLD tasks are not new-layout tasks: S1 / S11 / P1 / S11t refuse them (never silently pass)."""
    task = os.path.join(FIX, "old_tasks", "T15")
    meta = json.load(open(os.path.join(task, "meta.json")))
    rep = U.Report()
    U.check_tie_rel(task, meta, rep)
    assert rep.errors and rep.errors[0].startswith("facts/router_tie.json missing")
    rep = U.Report()
    U.check_preflight_record(task, meta, rep)
    assert rep.errors and rep.errors[0].startswith("facts/capture_summary.json: no preflight record")


def test_check_reference_io_synthetic(tmp_path):
    torch = pytest.importorskip("torch")
    task = str(tmp_path)
    os.makedirs(os.path.join(task, "layer_weights"))

    def step(seq_len, out_val):
        kw = [{"seq_len": seq_len, "block_ids": torch.tensor([0, 1]), "first_block": 0,
               "pages": torch.ones(2, 16, 8)}]
        return {"extra": {"seq_lens": torch.tensor([seq_len]), "kv_window": kw, "block_size": 16,
                          "slot_mapping": torch.tensor([17]), "layer_name": "model.layers.1.attn"},
                "out": (torch.full((1, 4), out_val), torch.ones(1, 4))}

    refs = {r: {"layer_index": 1, "steps": [step(1024, 1.0), step(1025, 1.0)]} for r in range(2)}
    meta = {"tp": 2, "context_buckets": [1024], "representative_index": 1}
    rep = U.Report()
    U.check_reference_io(task, meta, rep, need_kv=True, load=refs.get)
    assert rep.errors == [] and rep.info["live_reference"]["steps_per_rank"] == [2, 2], rep.errors
    refs[1]["steps"][1]["out"] = (torch.full((1, 4), float("nan")), torch.ones(1, 4))
    refs[1]["steps"][0]["extra"]["slot_mapping"] = torch.tensor([99])
    rep = U.Report()
    U.check_reference_io(task, meta, rep, need_kv=True, load=refs.get)
    assert "rank1 step 1: non-finite output" in rep.errors
    assert any(e.startswith("rank1 step 0: cache model.layers.1.attn: slot(s) [99]") for e in rep.errors)
    assert all(U.gate_of(e) == "R4" for e in rep.errors)
    rep = U.Report()
    U.check_reference_io(task, meta, rep, need_kv=False, load=refs.get)
    assert any(e.startswith("no-KV layer") for e in rep.errors)


# ---------------------------------------------------------------------------------------------------------------
# MKM2B-2: R5 on target_verify steps (GLM-I4 R x Q token rows; T07V controls step refused every verify step)
# ---------------------------------------------------------------------------------------------------------------

def _tv_step(pre, q, width=16, rows=None, n_valid=True, kv=None):
    import torch
    rows = rows if rows is not None else [p + j + 1 for p in pre for j in range(q)]
    pos = torch.full((len(rows), width), -1, dtype=torch.int32)
    for r, n in enumerate(rows):
        k = min(n, width)
        pos[r, :k] = torch.arange(n - k, n, dtype=torch.int32)
    rec = {"kind": "own", "positions": pos}
    if n_valid:
        rec["n_valid"] = (pos >= 0).sum(-1).tolist()
    return {"extra": {"topk_out": rec, "kv_window": [{"seq_len": s} for s in (kv or [p + q for p in pre])],
                      "verify": {"q_per_req": q, "prefix_lens": list(pre)}}}


def _dec_step(seq, width=16):
    import torch
    pos = torch.full((len(seq), width), -1, dtype=torch.int32)
    for r, n in enumerate(seq):
        k = min(n, width)
        pos[r, :k] = torch.arange(n - k, n, dtype=torch.int32)
    return {"extra": {"topk_out": {"kind": "own", "positions": pos}, "kv_window": [{"seq_len": s} for s in seq]}}


def test_r5_verify_steps_rows_r_times_q():
    decl = {"width": 16}
    # T07V shape: R 1 and 4, Q 6, short and long prefixes (rows shorter / longer than the width)
    ref = {"steps": [_tv_step([10], 6), _tv_step([3, 40, 7, 100], 6), _dec_step([11]), _dec_step([5, 50, 9, 200])]}
    assert U.topk_reference_problems(ref, decl) == []


def test_r5_decode_rule_unchanged():
    import torch
    decl = {"width": 16}
    s = _dec_step([5, 9])
    s["extra"]["topk_out"]["positions"] = s["extra"]["topk_out"]["positions"][:1]
    assert U.topk_reference_problems({"steps": [s]}, decl) == ["step 0: topk_out has 1 rows, the step 2 sequences"]
    s = _dec_step([5])
    s["extra"]["topk_out"]["positions"][0, :5] = torch.arange(1, 6, dtype=torch.int32)   # 5 == seq_len: outside
    probs = U.topk_reference_problems({"steps": [s]}, decl)
    assert probs == ["step 0: topk_out holds a position outside [0, seq_len) other than -1"]   # no row suffix (decode text)


def test_r5_verify_refusals():
    decl = {"width": 16}
    # wrong row count (the per-sequence count instead of R x Q)
    s = _tv_step([10], 6)
    s["extra"]["topk_out"]["positions"] = s["extra"]["topk_out"]["positions"][:1]
    s["extra"]["topk_out"].pop("n_valid")
    assert U.topk_reference_problems({"steps": [s]}, decl) == ["step 0: topk_out has 1 rows, the step 6 token rows (R x Q)"]
    # a row that sees a LATER draft token of its request (P + j + 2): refused (stricter than P + Q)
    s = _tv_step([10], 6, rows=[11, 13, 13, 14, 15, 16], n_valid=False)
    probs = U.topk_reference_problems({"steps": [s]}, decl)
    assert probs == ["step 0: topk_out holds a position outside [0, seq_len) other than -1 (row 1: limit 12)"]
    # kv_window disagrees with prefix_lens + Q
    s = _tv_step([10], 6, kv=[15])
    assert U.topk_reference_problems({"steps": [s]}, decl) == ["step 0: kv_window seq_lens [15] != prefix_lens + Q [16]"]
    # bad verify record
    s = _tv_step([10], 6)
    s["extra"]["verify"]["q_per_req"] = True
    assert U.topk_reference_problems({"steps": [s]}, decl) == [
        "step 0: extra.verify without an integer q_per_req >= 1 and integer prefix_lens >= 0"]
    # n_valid disagrees with the positions
    s = _tv_step([10], 6)
    s["extra"]["topk_out"]["n_valid"][2] += 1
    assert U.topk_reference_problems({"steps": [s]}, decl) == ["step 0: topk_out.n_valid disagrees with its positions"]


def test_r5_verify_equals_hook_rule():
    """The judge's verify branch == examples/sglang/hooks/cases_sglang_r1.py topk_reference_problems on the same steps."""
    import importlib.util
    hooks = os.path.join(LAYER, "examples", "sglang", "hooks")
    if hooks not in sys.path:
        sys.path.insert(0, hooks)
    spec = importlib.util.spec_from_file_location("_r1_for_r5", os.path.join(hooks, "cases_sglang_r1.py"))
    try:
        r1 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(r1)
        r1._topk_out()
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"hook module not importable on this host: {exc}")
    decl = {"width": 16}
    cases = [[_tv_step([10], 6)], [_tv_step([3, 40, 7, 100], 6)], [_tv_step([10], 6, rows=[11, 13, 13, 14, 15, 16])],
             [_tv_step([10], 6, kv=[15])]]
    for steps in cases:
        assert U.topk_reference_problems({"steps": steps}, decl) == r1.topk_reference_problems({"steps": steps}, decl)


def test_r5_verify_review_cases():
    """MKM2B-2 review: no kv window refused; multi-cache windows checked per cache; malformed n_valid a problem (no
    crash); Q == 1 judged as the old per-sequence rule (limit P + 1 == seq_len)."""
    decl = {"width": 16}
    s = _tv_step([10], 6)
    s["extra"].pop("kv_window")
    assert U.topk_reference_problems({"steps": [s]}, decl) == ["step 0: verify step without kv_window"]
    s = _tv_step([10, 20], 6)
    win = s["extra"].pop("kv_window")
    s["extra"]["kv_caches"] = [{"key": "kv", "kv_window": win}, {"key": "idx", "kv_window": [{"seq_len": 16}, {"seq_len": 25}]}]
    assert U.topk_reference_problems({"steps": [s]}, decl) == [
        "step 0: cache idx: kv_window seq_lens [16, 25] != prefix_lens + Q [16, 26]"]
    s["extra"]["kv_caches"][1]["kv_window"] = [{"seq_len": 16}, {"seq_len": 26}]
    assert U.topk_reference_problems({"steps": [s]}, decl) == []
    for bad in (5, {"a": 1}, [None] * 6, [True] * 6):
        s = _tv_step([10], 6)
        s["extra"]["topk_out"]["n_valid"] = bad
        assert U.topk_reference_problems({"steps": [s]}, decl) == ["step 0: topk_out.n_valid is not a list of integers"]
    s = _tv_step([10], 6)
    s["extra"]["verify"]["q_per_req"] = 10 ** 7          # rows != R x Q: refused without building the limits
    assert U.topk_reference_problems({"steps": [s]}, decl)[-1].startswith("step 0: topk_out has 6 rows, the step 10000000")
    ok, bad = _tv_step([7, 30], 1, n_valid=False), _tv_step([7, 30], 1, rows=[9, 31], n_valid=False)
    assert U.topk_reference_problems({"steps": [ok]}, decl) == []
    assert U.topk_reference_problems({"steps": [bad]}, decl) == [
        "step 0: topk_out holds a position outside [0, seq_len) other than -1 (row 0: limit 8)"]
