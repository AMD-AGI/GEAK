"""handback_check.py (judge_specs §9) + pack_handback.py on a synthetic task snapshot / work dir (CPU)."""
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "fixtures", "handback"))
TOOLS = os.path.join(os.path.dirname(HERE), "skills", "layer-optimize", "tools")
sys.path.insert(0, TOOLS)

import hb_fixture as FX  # noqa: E402
import handback_check as HC  # noqa: E402
import pack_handback as PK  # noqa: E402


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(HC, "run_model_build", FX.fake_build)   # MKHAND1: no framework here
    monkeypatch.setattr(HC, "reference_reader", lambda fw: FX.READER)   # MKHAND1: the toy reader
    try:
        import contract_finish  # noqa: F401
        has_cf = hasattr(contract_finish, "load_refusals")
    except ImportError:
        has_cf = False
    if not has_cf:
        monkeypatch.setattr(HC, "_load_refusals", FX.load_refusals)
    task = FX.make_task(str(tmp_path))
    work, sha = FX.make_work(str(tmp_path), task, tree_sha=HC.FG.tree_sha)
    out = os.path.join(work, "handback")
    return {"task": task, "work": work, "sha": sha, "out": out, "contract": os.path.join(work, "contract")}


def _pack(e):
    return PK.pack(e["task"], e["work"], e["out"])


def _accepting(e):
    p = os.path.join(e["work"], "verdict", "direct.json")
    return FX.r(p), HC._sha(p)


def _check(e, **kw):
    acc, sha = _accepting(e)
    kw.setdefault("accepting", acc)
    kw.setdefault("accepting_sha", sha)
    return HC.check(e["out"], e["task"], contract=e["contract"], **kw)


def test_pack_then_check_passes(env):
    r = _pack(env)
    assert r["ok"], r["problems"]
    for f in ("kernel_src/mk_adapter.py", "support.json", "init.py", "ut_result.json", "notes.md", "handback.json"):
        assert os.path.isfile(os.path.join(env["out"], f)), f
    c = _check(env)
    assert c["ok"], c["problems"]
    assert not c["lhbnc"]["lhbnc"]


def test_support_json_content(env):
    _pack(env)
    s = FX.r(os.path.join(env["out"], "support.json"))
    assert s["phases"] == ["decode"]
    assert s["widths"] == [1, 2]                      # contract widths ∩ frozen widths
    assert s["max_context"] == 2050      # MKCTX1: 2048 + 2 judged eager steps
    assert (s["tp"], s["ep"], s["layers"]) == ([2], [1], [3, 7])
    assert s["required_gpu_count"] == 2
    for x in ("width not in [1, 2]", "tp != 2", "context > 2050", "LoRA adapters"):
        assert x in s["refusals"]


def test_support_of_matches_old(env, old_tree, tmp_path):
    """support_of on the same task / contract == OLD handback.support_of (OLD reads ut_manifest.json for the phases)."""
    meta = FX.r(os.path.join(env["task"], "meta.json"))
    ks = os.path.join(env["work"], "direct", "installed", "kernel_src")
    refs = [dict(x, source="contract") for x in FX.REFUSALS]
    new, full = HC.support_of(env["task"], meta, env["contract"], refs, ks=ks)
    old_task = str(tmp_path / "old_task")
    subprocess.run(["cp", "-r", env["task"], old_task], check=True)
    os.symlink(os.path.join(old_task, "cases.json"), os.path.join(old_task, "ut_manifest.json"))
    code = ("import json,sys;sys.path.insert(0,%r);import handback as H;m=json.load(open(%r));"
            "print(json.dumps(H.support_of(%r,m,%r,%r,ks=%r)[0],sort_keys=True))"
            % (os.path.join(old_tree, "kernel_workflow", "layer", "scripts"), os.path.join(old_task, "meta.json"),
               old_task, env["contract"], refs, ks))
    p = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    if p.returncode != 0:
        pytest.skip(f"OLD handback not importable here: {p.stderr[-300:]}")
    old = json.loads(p.stdout.strip().splitlines()[-1])
    # MKCTX1 (the one intended deviation from OLD): max_context is the largest judged kernel seq_len (the bucket
    # label 2048 + the 2 eager steps), not the bucket label; the "context > N" refusal follows it
    assert old["max_context"] == 2048 and new["max_context"] == 2050
    old["max_context"] = 2050
    old["refusals"] = ["context > 2050" if r == "context > 2048" else r for r in old["refusals"]]
    assert old == json.loads(json.dumps(new, sort_keys=True))


def test_ut_result_bound_to_verdict_sha(env):
    assert _pack(env)["ok"]
    ut = FX.r(os.path.join(env["out"], "ut_result.json"))
    acc, sha = _accepting(env)
    assert ut["accepting_verdict_sha256"] == sha and ut["accepted_from"] == "direct"
    # another verdict (same content, other bytes) is not the one ut_result.json names
    c = _check(env, accepting_sha="0" * 64)
    assert any("accepting_verdict_sha256" in p for p in c["problems"])
    # a verdict that judged another kernel_src
    c = _check(env, accepting=dict(acc, kernel_src_sha="f" * 64))
    assert any("judged kernel_src sha" in p for p in c["problems"])
    # a failing verdict
    c = _check(env, accepting=dict(acc, ok=False))
    assert any("not a passing direct verdict" in p for p in c["problems"])


def test_optimize_verdict_accepted(env):
    ks = FX.kernel_src(os.path.join(env["work"], "optimize", "installed", "kernel_src"), extra="# faster\n")
    sha = HC.FG.tree_sha(ks)
    FX.w(os.path.join(env["work"], "verdict", "optimize.json"),
         {"ok": True, "stage": "optimize", "status": "accepted", "problems": [],
          "winner": {"label": "worktree", "kernel_src_sha": sha, "speedup": 2.1, "launches_per_layer": 1}})
    r = _pack(env)
    assert r["ok"], r["problems"]
    assert r["accepted_from"] == "optimize"
    p = os.path.join(env["work"], "verdict", "optimize.json")
    c = HC.check(env["out"], env["task"], contract=env["contract"], accepting=FX.r(p), accepting_sha=HC._sha(p))
    assert c["ok"], c["problems"]


def test_manifest_sha_mismatch(env):
    _pack(env)
    with open(os.path.join(env["out"], "notes.md"), "a") as fh:
        fh.write("edited\n")
    c = _check(env)
    assert any("files changed since pack" in p for p in c["problems"])


def test_kernel_src_changed_after_pack(env):
    _pack(env)
    with open(os.path.join(env["out"], "kernel_src", f"mk_{FX.KIND}.py"), "a") as fh:
        fh.write("# x\n")
    c = _check(env)
    assert any("not of this kernel_src" in p for p in c["problems"])


def test_support_json_edit_refused(env):
    _pack(env)
    s = FX.r(os.path.join(env["out"], "support.json"))
    s["widths"] = [1, 2, 4]
    FX.w(os.path.join(env["out"], "support.json"), s)
    c = _check(env)
    assert any("support.json widths" in p for p in c["problems"])


def test_pack_refuses_without_accepted_verdict(env):
    os.remove(os.path.join(env["work"], "verdict", "direct.json"))
    r = _pack(env)
    assert not r["ok"] and any("direct.json" in p for p in r["problems"])


def test_fallback_tol_1e_12():
    assert HC.FALLBACK_TOL == 1e-12
    assert HC.C["FALLBACK_TOL"] == 1e-12


def test_gpu_check_builds_variants_and_judges(env, monkeypatch):
    assert _pack(env)["ok"]
    calls = {"cand": []}

    class FakeGate:
        @staticmethod
        def candidate_ws(task, ks, dst, patch):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            subprocess.run(["cp", "-r", task, dst], check=True)
            subprocess.run(["rm", "-rf", os.path.join(dst, "kernel_src")], check=True)
            subprocess.run(["cp", "-r", ks, os.path.join(dst, "kernel_src")], check=True)
            m = FX.r(os.path.join(dst, "meta.json"))
            if patch and "tol" in patch:
                m["tol"] = patch["tol"]
            os.remove(os.path.join(dst, "meta.json"))
            FX.w(os.path.join(dst, "meta.json"), m)
            calls["cand"].append((dst, dict(patch)))
            return dst

    monkeypatch.setattr(HC, "_gate", lambda: FakeGate)
    runs, gates = [], []

    def run(d, log):
        runs.append(d)
        if "fallback_context" in d:      # MKCTX1: the adapter's own context refusal, as a real run prints it
            with open(log, "w") as fh:
                fh.write(SKIP_CTX)
        return {"correctness": "PASS", "log": log}

    def gate(d, gout):
        gates.append(d)
        return {"ok": True, "launches_per_layer": 1, "problems": []}

    meta = FX.r(os.path.join(env["task"], "meta.json"))
    support = FX.r(os.path.join(env["out"], "support.json"))
    g = HC.gpu_check(env["out"], env["task"], meta, support, os.path.join(env["work"], "gpu"), run=run, gate=gate,
                     meta_patch=FX.META_PATCH)
    assert not g["problems"], g["problems"]
    assert g["fallback"]["width"] == 4 and g["fallback"]["tol"] == 1e-12
    fdir = runs[0]
    fm = FX.r(os.path.join(fdir, "meta.json"))
    assert fm["widths"] == [4] and fm["tol"] == 1e-12 and fm["context_buckets"] == [1024, 2048]
    spec_line = [ln for ln in open(os.path.join(fdir, "layer_hooks.py")) if ln.startswith("SPEC = ")][0]
    assert json.loads(spec_line[len("SPEC = "):])["widths"] == [4]
    man = FX.r(os.path.join(fdir, "cases.json"))
    assert {c["width"] for c in man["layer_cases"]} == {4}
    # the copy is re-pinned: its own integrity holds; the frozen task is unchanged
    import importlib.util
    spec = importlib.util.spec_from_file_location("x_int", os.path.join(fdir, "mk_ut", "integrity.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.verify_integrity(fdir, fm) == []
    assert mod.verify_integrity(env["task"], FX.r(os.path.join(env["task"], "meta.json"))) == []
    assert calls["cand"][0][1] == FX.META_PATCH
    # a fallback that does not reproduce native fails; a boundary with two launches fails
    g = HC.gpu_check(env["out"], env["task"], meta, support, os.path.join(env["work"], "gpu2"),
                     run=lambda d, log: {"correctness": "FAIL", "log": log},
                     gate=lambda d, o: {"ok": True, "launches_per_layer": 2, "problems": []})
    assert any("not native byte for byte" in p for p in g["problems"])
    assert any("2 launches per layer" in p for p in g["problems"])


def test_gpu_check_refuses_verify_variants(env):
    meta = FX.r(os.path.join(env["task"], "meta.json"))
    meta["mt"] = {"phases": ["decode", "target_verify"], "verify": {"q_per_req": 4, "num_reqs": [1, 4]}}
    support = {"phases": ["decode", "target_verify"], "widths": [1], "max_context": 2048,
               "cases": [{"phase": "target_verify", "width": 4, "q_per_req": 4}]}
    called = []
    g = HC.gpu_check("/nonexistent", env["task"], meta, support, os.path.join(env["work"], "gpu3"),
                     run=lambda d, log: called.append(d) or {}, gate=lambda d, o: called.append(d) or {})
    # MKMTP: verify variants are carried (tests/test_handback_verify.py); one that cannot be built (no kernel_src,
    # a task without verify facts / cases) is refused before any GPU leg, never skipped
    assert g["problems"] and not called
    assert any(p.startswith("gpu: ") for p in g["problems"]), g["problems"]
    assert not any("M2-H3" in p for p in g["problems"])


def test_verify_final_body(env, monkeypatch):
    assert _pack(env)["ok"]
    acc, sha = _accepting(env)
    body = HC.verify_final(env["out"], env["task"], accepting=acc, accepting_sha=sha, contract=env["contract"],
                           meta_patch=FX.META_PATCH, work=os.path.join(env["work"], "j"), gpu_ids="0,1", gpu=False)
    assert body["ok"], body["problems"]
    assert body["accepted_from"] == "direct" and body["kernel_src_sha"] == env["sha"]
    assert body["ok"] == (not body["problems"])


def test_variant_cases_rewrites_only_the_spec_line():
    text = FX.hooks_py([1, 2, 4], [1024, 2048])
    new = HC.variant_cases(text, [8], [1024])
    assert "# T19: SPEC = {\"x\": 1}" in new
    assert json.loads([ln for ln in new.splitlines() if ln.startswith("SPEC = ")][0][7:])["widths"] == [8]
    with pytest.raises(ValueError):
        HC.variant_cases("SPEC = {\n 'a': 1}\n", [1], [1])


def test_tree_sha_same_rule_as_direct_gate(tmp_path):
    try:
        import direct_gate
    except Exception:  # noqa: BLE001
        pytest.skip("direct_gate not importable here")
    ks = FX.kernel_src(str(tmp_path / "ks"))
    assert direct_gate.tree_sha(ks) == HC.FG.tree_sha(ks)


def test_pack_reads_the_judged_contract_snapshot(env):
    """MKREV: pack uses verdict/contract.snapshot/contract (what the final verify re-derives support.json from),
    never the live W/contract an agent may still edit after the Contract verdict."""
    import shutil
    snap = os.path.join(env["work"], "verdict", "contract.snapshot", "contract")
    shutil.copytree(env["contract"], snap)
    with open(os.path.join(env["contract"], "refusals.json"), "w") as fh:
        fh.write("not json: edited after the verdict")
    r = _pack(env)
    assert r["ok"], r["problems"]
    man = FX.r(os.path.join(env["out"], "handback.json"))
    assert man["sources"]["support.json"]["contract"] == snap


# MKCTX1: the exact boundary on the GPU -- the largest legal step runs the kernel (the boundary leg, at the largest
# bucket, whose last judged step is max_context), one token more never does: a decode variant at ctx = max_context
# (its first step has seq_len max_context + 1) under a harness maximum above it runs NATIVE byte for byte, and the
# adapter's own claims say why ("[mk_step] skipped", claim "context"); an engaged kernel or no such record fails.
def _ctx_env(env, monkeypatch, log_line):
    assert _pack(env)["ok"]

    class FakeGate:
        @staticmethod
        def candidate_ws(task, ks, dst, patch):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            subprocess.run(["cp", "-r", task, dst], check=True)
            subprocess.run(["rm", "-rf", os.path.join(dst, "kernel_src")], check=True)
            subprocess.run(["cp", "-r", ks, os.path.join(dst, "kernel_src")], check=True)
            import contract_finish
            m = contract_finish.apply_meta_patch(FX.r(os.path.join(dst, "meta.json")), patch or {})
            os.remove(os.path.join(dst, "meta.json"))
            FX.w(os.path.join(dst, "meta.json"), m)
            return dst

    monkeypatch.setattr(HC, "_gate", lambda: FakeGate)
    runs = []

    def run(d, log):
        runs.append(d)
        with open(log, "w") as fh:
            fh.write(log_line if "fallback_context" in d else "")
        return {"correctness": "PASS", "log": log}

    meta = FX.r(os.path.join(env["task"], "meta.json"))
    support = FX.r(os.path.join(env["out"], "support.json"))
    g = HC.gpu_check(env["out"], env["task"], meta, support, os.path.join(env["work"], "gpu_ctx"), run=run,
                     gate=lambda d, out: {"ok": True, "launches_per_layer": 1, "problems": []},
                     meta_patch=FX.META_PATCH)
    return g, runs, support


SKIP_CTX = ('[mk_step] {"event": "skipped", "claim": "context", "layer": "MkToyLayer", "index": 3, '
            '"step": ["decode", 1, 1], "reason": "context 2051 > max_context 2050", "fallback": "native"}\n')


def test_gpu_context_fallback_leg(env, monkeypatch):
    g, runs, support = _ctx_env(env, monkeypatch, SKIP_CTX)
    assert not g["problems"], g["problems"]
    mc = support["max_context"]
    cdir = [d for d in runs if "fallback_context" in d]
    assert len(cdir) == 1 and g["fallback_context"]["correctness"] == "PASS"
    cm = FX.r(os.path.join(cdir[0], "meta.json"))
    assert cm["context_buckets"] == [mc] and cm["tol"] == 1e-12
    assert int(cm["regime"]["engine"]["max_model_len"]) > mc + 1          # graphs: the bound is above max_context too
    cases = FX.r(os.path.join(cdir[0], "cases.json"))["layer_cases"]
    assert {c["ctx"] for c in cases} == {mc}                               # step 0: seq_len max_context + 1


@pytest.mark.parametrize("line,why", [("", "claim"),
                                      (SKIP_CTX + '[mk_guard] {"event": "engaged", "layer": "MkToyLayer"}\n', "engaged")])
def test_gpu_context_fallback_leg_needs_evidence(env, monkeypatch, line, why):
    g, _, _ = _ctx_env(env, monkeypatch, line)
    assert any("context" in p and why in p for p in g["problems"]), g["problems"]


def test_gpu_variants_capped_at_the_harness_maximum(env, monkeypatch):
    """MKCTX1 (T15 pilot): a variant case never runs past its harness maximum - 1 (= max_context): the fallback /
    boundary variants cap each case's steps at (max_model_len - 1 - ctx) / Q like the frozen cases (write_cases
    max_seq_len); the context fallback leg runs on its raised maximum (its steps are not capped below it)."""
    g, runs, support = _ctx_env(env, monkeypatch, SKIP_CTX)
    assert not g["problems"], g["problems"]
    mc = support["max_context"]                                       # 2050; harness max_model_len 2051
    for d in runs:
        cases = FX.r(os.path.join(d, "cases.json"))["layer_cases"]
        top = max(int(c["ctx"]) + int(c["steps"]) for c in cases)
        hm = int(FX.r(os.path.join(d, "meta.json"))["regime"]["engine"]["max_model_len"])
        assert top <= hm - 1, (d, [(c["sig"], c["steps"]) for c in cases], hm)
        if "fallback_context" not in d:
            assert {c["sig"]: c["steps"] for c in cases if int(c["ctx"]) == 2048} and \
                all(c["steps"] == 2 for c in cases if int(c["ctx"]) == 2048)


# MKCTX1 review fixes (REVIEW_ctx1.md)
def test_context_leg_has_no_fresh_steps(env, monkeypatch):
    """BLOCKER-1: the harness's fresh sequence (decode from position 0, in support) would engage the kernel in the
    context leg: the variant's SPEC turns it off (fresh_steps 0), so every step of the leg is above max_context."""
    g, runs, support = _ctx_env(env, monkeypatch, SKIP_CTX)
    cdir = [d for d in runs if "fallback_context" in d][0]
    spec = [ln for ln in open(os.path.join(cdir, "layer_hooks.py")) if ln.startswith("SPEC = ")][0]
    assert json.loads(spec[len("SPEC = "):])["fresh_steps"] == 0
    for d in runs:
        if "fallback_context" not in d:
            s = [ln for ln in open(os.path.join(d, "layer_hooks.py")) if ln.startswith("SPEC = ")][0]
            assert "fresh_steps" not in json.loads(s[len("SPEC = "):])         # the other legs keep it


def test_context_leg_harness_bounded_by_the_model(env, monkeypatch):
    """MAJOR-5: the leg's harness maximum is max_context + its recorded steps + 1 (not a fixed +64), never above the
    model's own maximum position; when max_context + 1 is already the model's maximum the leg is skipped (a step above
    it cannot exist) with a warning."""
    g, runs, support = _ctx_env(env, monkeypatch, SKIP_CTX)
    mc = support["max_context"]
    cm = FX.r(os.path.join([d for d in runs if "fallback_context" in d][0], "meta.json"))
    assert int(cm["regime"]["engine"]["max_model_len"]) == mc + 8          # 7 recorded steps + 1
    cfg = os.path.join(os.path.dirname(env["task"]), "model", "config.json")
    FX.w(cfg, dict(FX.r(cfg), max_position_embeddings=mc + 1))
    g2, runs2, _ = _ctx_env_again(env, monkeypatch)
    assert not [d for d in runs2 if "fallback_context" in d]
    assert any("context fallback" in w and "skipped" in w for w in g2["warnings"]), g2["warnings"]


def _ctx_env_again(env, monkeypatch):
    runs = []

    def run(d, log):
        runs.append(d)
        with open(log, "w") as fh:
            fh.write(SKIP_CTX if "fallback_context" in d else "")
        return {"correctness": "PASS", "log": log}
    meta = FX.r(os.path.join(env["task"], "meta.json"))
    support = FX.r(os.path.join(env["out"], "support.json"))
    g = HC.gpu_check(env["out"], env["task"], meta, support, os.path.join(env["work"], "gpu_ctx2"), run=run,
                     gate=lambda d, out: {"ok": True, "launches_per_layer": 1, "problems": []},
                     meta_patch=FX.META_PATCH)
    return g, runs, support


def test_judged_contexts_non_mt_is_the_label(tmp_path):
    """MAJOR-2: the non-MT harness picks a sig's steps by seq_len within +-8 (steps_near): the eager steps of a bucket
    are not that case's own first steps, so nothing larger than the label is claimed for a task without meta.mt."""
    t = os.path.join(str(tmp_path), "t")
    os.makedirs(t)
    FX.w(os.path.join(t, "cases.json"), {"layer_cases": [{"sig": "w1_ctx8190", "regime": "decode", "width": 1,
                                                          "ctx": 8190, "steps": 2}]})
    assert HC.judged_contexts(t, {"context_buckets": [8190], "widths": [1]}) == {}
    assert HC.judged_contexts(t, {"context_buckets": [8190], "widths": [1],
                                  "mt": {"schema": "mk.mt/1", "phases": ["decode"]}}) == {"decode": 8192}


def test_flag_last_occurrence_and_vllm_spec_rule():
    """MINOR-3: the server's argparse keeps the LAST of a repeated flag; MINOR-2: a vLLM speculative task still runs
    at max_context + 1 (vLLM verify steps stay <= M - 1); only SGLang speculative / drafter tasks are exempt."""
    mc = {"max_context": 8192}
    m = {"framework": {"name": "vllm"}, "regime": {"framework": "vllm", "engine": {"max_model_len": 8193},
                                                    "serve_flags": ["--max-model-len", "8193", "--max-model-len", "32768"]}}
    assert any("harness" in p for p in HC.context_max_problems(m, mc))
    v = {"framework": {"name": "vllm"}, "regime": {"framework": "vllm", "engine": {"max_model_len": 32768},
                                                    "serve_flags": ["--max-model-len", "32768", "--speculative-config", "{}"]}}
    assert any("max_context" in p for p in HC.context_max_problems(v, mc))
