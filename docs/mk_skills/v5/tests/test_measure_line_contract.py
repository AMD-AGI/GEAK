"""Measure-line contract between a frozen layer task built by feat/mk_skills and GEAK V5's shared Optimize reader.

CPU only. The branch side is the vendored task runtime ``mk_ut/rank_exec.py`` (source:
``e2e_workflow/knowledge/kernel_extraction_skills/kernel-ut/layer/judge/rank_exec.py``, copied into every task by
``mkut.py``), started by the pinned launcher ``layer/task_template/unittest.py``. Its GPU legs are replaced by stubs
(the same stubs as ``kernel-ut/layer/tests/test_rank_exec.py::_wire``); ``main()`` and its print statements run
unchanged. The V5 side is the reader's regexes (copied below with their source line) and, when the
``upstream/geak-x-preview`` ref is present in this repository, V5's own ``measure.sh`` + ``run_task_entry.py`` run on
a fake task. The last tests smoke the adapter's ``prompt.sh`` against the V5 worker interface.
"""
import contextlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys

import pytest

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
V5_DOCS = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
LAYER = os.path.join(REPO, "e2e_workflow", "knowledge", "kernel_extraction_skills", "kernel-ut", "layer")
JUDGE = os.path.join(LAYER, "judge")
V5_REF = "upstream/geak-x-preview"
V5_MEASURE = "geakx/stages/optimize/measure.sh"
V5_ENTRY = "geakx/engine/campaign/run_task_entry.py"

# from: upstream/geak-x-preview:geakx/stages/optimize/measure.sh:46
V5_SPEEDUP_LINE = """  sp="$(grep -oE 'GEAK_GEOMEAN_SPEEDUP [^[:space:]]+' "$RUN/.measure.log" | tail -1 | awk '{print $2}')\""""
# from: upstream/geak-x-preview:geakx/stages/optimize/measure.sh:47
V5_CORRECTNESS_LINE = """  ok=0; grep -q '^CORRECTNESS: PASS' "$RUN/.measure.log" && ok=1"""
V5_SPEEDUP_ERE = "GEAK_GEOMEAN_SPEEDUP [^[:space:]]+"        # grep -oE (POSIX ERE), then awk '{print $2}', tail -1
V5_CORRECTNESS_BRE = "^CORRECTNESS: PASS"                   # grep -q (POSIX BRE)
# Python spellings of the same two patterns ([[:space:]] == \s for ASCII text; BRE '^' == re.M '^' per line)
SPEEDUP_RE = re.compile(V5_SPEEDUP_ERE.replace("[^[:space:]]", r"[^\s]"))
CORRECTNESS_RE = re.compile(V5_CORRECTNESS_BRE, re.M)


def v5_parse(text):
    """(ok, speedup string) exactly as measure.sh:45-47 + the finite-positive check at :211-223."""
    hits = SPEEDUP_RE.findall(text)
    sp = hits[-1].split()[1] if hits else ""
    ok = 1 if CORRECTNESS_RE.search(text) else 0
    try:
        valid = math.isfinite(float(sp)) and float(sp) > 0
    except ValueError:
        valid = False
    return (ok, sp) if valid else (0, "")


def grep_parse(text, tmp_path):
    """The same with the real grep binary and the verbatim V5 patterns."""
    log = tmp_path / ".measure.log"
    log.write_text(text)
    sp = subprocess.run(["grep", "-oE", V5_SPEEDUP_ERE, str(log)], capture_output=True, text=True).stdout
    sp = sp.strip().splitlines()[-1].split()[1] if sp.strip() else ""
    ok = subprocess.run(["grep", "-q", V5_CORRECTNESS_BRE, str(log)]).returncode == 0
    return int(ok), sp


def v5_show(path):
    r = subprocess.run(["git", "-C", REPO, "show", f"{V5_REF}:{path}"], capture_output=True, text=True)
    if r.returncode:
        pytest.skip(f"{V5_REF}:{path} not available in {REPO}")
    return r.stdout


# ---- the fake task (CPU): runtime files of the UT manifest, the pinned launcher, stubbed GPU legs ------------------
META = {"ut_mode": "lite", "tp": 1, "tol": 0.01, "regime": {"enforce_eager": True}, "random_draws": 2,
        "target_callable": "fake:fn"}

STUBS = r'''
import concurrent.futures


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
        return {"weighted": 1.25, "reason": ""}


def wire(rx, ok=True, speedups=(1.25, 1.25)):
    """test_rank_exec.py::_wire: legs, pools, correctness and timing stubbed; main() and its prints unchanged."""
    done = concurrent.futures.Future()
    done.set_result(None)
    rx.start_legs = lambda task, meta: (_FakeH, "base", "cand", done)
    rx.open_pools = lambda task, specs, timeout=0: {s[0]: _Pool(s[0]) for s in specs}
    rx.close_pools = lambda pools, kill=False: None
    rx.run_correctness = lambda task, meta, **kw: (ok, [], {"rank0": {}}, {"max_rel_err": 0.001, "cases": 2})
    per_case = [{"sig": f"decode_b{i}", "baseline_ms": 1.0, "optimized_ms": 1.0 / s, "speedup": s, "reps": 3,
                 "clean": 3, "timing_status": "ok", "pair_ratios": [s], "contended_pairs": [], "ratio_spread": 0.0,
                 "backoff_s": 0.0, "host_load": [0.1], "rank_ms": {"baseline": [1.0], "current": [1.0 / s]}}
                for i, s in enumerate(speedups)]
    receipt = {c["sig"]: {"baseline": {"primed": True}, "current": {"primed": True}, "cache_mode": "read-evict"}
               for c in per_case}
    rx.measure_legs = lambda *a, **kw: (per_case, receipt)
'''

# a task entry = the pinned launcher (task_template/unittest.py) + the stubs wired in before main()
ENTRY = '''#!/usr/bin/env python3
import importlib.util, os, sys
_TASK = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _TASK]
_spec = importlib.util.spec_from_file_location("mk_ut_rank_exec", os.path.join(_TASK, "mk_ut", "rank_exec.py"))
_rx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rx)
%s
wire(_rx, ok=os.environ.get("FAKE_CORRECT", "1") == "1")
if __name__ == "__main__":
    sys.exit(_rx.main(_TASK, sys.argv[1:]))
'''


def make_task(root):
    task = root / "fake_layer_task"
    (task / "mk_ut").mkdir(parents=True)
    runtime = json.load(open(os.path.join(JUDGE, "manifest.json")))["runtime"]      # what mkut.py vendors
    for rel in runtime:
        shutil.copy2(os.path.join(LAYER, rel), task / "mk_ut" / os.path.basename(rel))
    (task / "mk_ut" / "__init__.py").write_text("")
    (task / "mk_ut" / "synth_ref.py").write_text(              # the reference build, stubbed (no GPU, no model)
        "def build(task, widen=True):\n    return {'ok': True, 'built': False, 'key': 'k', 'seconds': 0.0}\n")
    (task / "kernel_src").mkdir()
    (task / "kernel_src" / "mk_adapter.py").write_text("# native seed\n")
    (task / "meta.json").write_text(json.dumps(META))
    launcher = open(os.path.join(LAYER, "task_template", "unittest.py")).read()
    assert 'os.path.join(_TASK, "mk_ut", "rank_exec.py")' in launcher and "_rx.main(_TASK, sys.argv[1:])" in launcher
    (task / "unittest.py").write_text(ENTRY % STUBS)
    return task


def load_rx(task):
    import importlib.util
    saved = list(sys.path)
    try:
        spec = importlib.util.spec_from_file_location(f"_v5_rx_{os.urandom(4).hex()}",
                                                      str(task / "mk_ut" / "rank_exec.py"))
        rx = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rx)
        return rx
    finally:
        sys.path[:] = saved


def run_main(rx, task, argv):
    buf, saved = io.StringIO(), list(sys.path)
    try:
        with contextlib.redirect_stdout(buf):
            code = rx.main(str(task), argv)
    finally:
        sys.path[:] = saved
    return code, buf.getvalue()


@pytest.fixture()
def env_gpu(monkeypatch):
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("GEAK_GPU_GROUP", raising=False)


# ---- tests -------------------------------------------------------------------------------------------------------
def test_regex_copies_match_v5():
    lines = v5_show(V5_MEASURE).splitlines()
    assert lines[46 - 1] == V5_SPEEDUP_LINE
    assert lines[47 - 1] == V5_CORRECTNESS_LINE
    assert f"'{V5_SPEEDUP_ERE}'" in V5_SPEEDUP_LINE and f"'{V5_CORRECTNESS_BRE}'" in V5_CORRECTNESS_LINE
    # the shared reader runs the bare entry (no flags), which the layer runtime treats as correctness + timing
    assert 'python3 "$here/run_task_entry.py" "$TASK_DIR" unittest.py 201>&-' in lines[34 - 1]


@pytest.mark.parametrize("argv", [[], ["--validation-mode", "performance"]])
def test_rank_exec_lines_parse_with_v5_regex(tmp_path, env_gpu, argv):
    task = make_task(tmp_path)
    rx = load_rx(task)
    ns = {}
    exec(STUBS, ns)
    ns["wire"](rx, ok=True)
    code, out = run_main(rx, task, argv)
    assert code == 0, out
    assert "CORRECTNESS: PASS" in out.splitlines() and "GEAK_GEOMEAN_SPEEDUP 1.25" in out.splitlines()
    assert v5_parse(out) == (1, "1.25")
    assert grep_parse(out, tmp_path) == (1, "1.25")
    assert not re.search(r"GEAK_GEOMEAN_SPEEDUP:", out)          # not the OLD colon form


def test_rank_exec_fail_and_correctness_only_give_no_speed(tmp_path, env_gpu):
    task = make_task(tmp_path)
    rx = load_rx(task)
    ns = {}
    exec(STUBS, ns)
    ns["wire"](rx, ok=False)
    code, out = run_main(rx, task, [])
    assert code == 1 and "CORRECTNESS: FAIL" in out.splitlines()
    assert v5_parse(out) == (0, "") and grep_parse(out, tmp_path) == (0, "")
    ns["wire"](rx, ok=True)
    code, out = run_main(rx, task, ["--validation-mode", "correctness"])
    assert code == 0 and v5_parse(out) == (0, "")                 # PASS but no speedup = no measurement
    with pytest.raises(SystemExit) as exc, contextlib.redirect_stderr(io.StringIO()):
        rx.parse_args(["--validation-mode", "performance", "--reuse"])
    assert exc.value.code == 2                                   # V5's `--reuse` flag is not part of the layer CLI


@pytest.mark.parametrize("delegate", [False, True])
@pytest.mark.parametrize("correct,expect", [("1", "STATUS=1 SPEEDUP=1.25 CLEAN= SINGLE=0"),
                                            ("0", "STATUS=0 SPEEDUP= CLEAN= SINGLE=0")])
def test_v5_measure_sh_reads_the_layer_task(tmp_path, correct, expect, delegate):
    """V5's own measure.sh + run_task_entry.py (from the git ref, unmodified) on the fake layer task."""
    v5 = tmp_path / "v5"
    (v5 / "geakx" / "stages" / "optimize" / "monokernel-layer").mkdir(parents=True)
    (v5 / "geakx" / "engine" / "campaign").mkdir(parents=True)
    (v5 / V5_MEASURE).write_text(v5_show(V5_MEASURE))
    (v5 / V5_ENTRY).write_text(v5_show(V5_ENTRY))
    hook = v5 / V5_MEASURE
    if delegate:     # this branch's adapter hook, which must only delegate to the shared reader
        hook = v5 / "geakx" / "stages" / "optimize" / "monokernel-layer" / "measure.sh"
        shutil.copy2(os.path.join(V5_DOCS, "geakx", "stages", "optimize", "monokernel-layer", "measure.sh"), hook)
    task = make_task(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("WORK_ROOT", "WORKLOAD_", "GEAK_GPU"))}
    env.update(TASK_DIR=str(task), RUN_DIR=str(run), MEASURE_TIMEOUT="300", HIP_VISIBLE_DEVICES="0",
               MEASURE_NATIVE_RC_FILE=str(run / "native_rc"), FAKE_CORRECT=correct, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run(["bash", str(hook)], capture_output=True, text=True, env=env, timeout=600)
    log = (run / ".measure.log").read_text()
    assert r.returncode == 0, r.stderr + log
    assert r.stdout.strip().splitlines()[-1] == expect, log
    assert (run / "native_rc").read_text().strip() == ("0" if correct == "1" else "1")
    assert ("GEAK_GEOMEAN_SPEEDUP 1.25" in log.splitlines()) == (correct == "1")


# ---- the adapter's prompt.sh (worker interface smoke, CPU) --------------------------------------------------------
def _prompt_env(tmp_path, gpu_ids="0,1", frozen="0,1"):
    geak = tmp_path / "geak_v5"
    (geak / "omni" / "monokernel").mkdir(parents=True)
    shutil.copy2(os.path.join(V5_DOCS, "omni", "monokernel", "SKILL.md"), geak / "omni" / "monokernel" / "SKILL.md")
    work_root = tmp_path / "work"
    la = work_root / "tools" / "geak-mk" / "kernel_workflow" / "layer_author"
    (la / "judge").mkdir(parents=True)
    (la / "layer_author.js").write_text("// stub\n")
    (la / "judge" / "cold_verify.py").write_text("# stub\n")
    task = tmp_path / "tasks" / "m_attn_tp2_task"
    for d in ("run", "verdict", "kernel_src"):
        (task / d).mkdir(parents=True)
    (task / "meta.json").write_text(json.dumps({"layer_kind": "attn+moe", "required_gpus": 2, "tp": 2,
                                                "phases": ["decode"]}))
    (task / "run" / "requested_kernel.json").write_text(json.dumps({"level": "L4", "required_gpu_count": 2}))
    (task / "verdict" / "ut.json").write_text(json.dumps({"ok": True}))
    (task / "verdict" / "ut.inputs.json").write_text(json.dumps({"env": {"gpu_ids": frozen}}))
    run = work_root / "runs" / "m_attn_tp2_task"
    (run / "attempt_3").mkdir(parents=True)
    env = dict(os.environ, K="m_attn_tp2_task", TASK_DIR=str(task), KERNEL_SRC="mk_adapter.py",
               KERNEL_SRC_ALL="mk_adapter.py", ATTEMPT="3", BEST_SPEEDUP="1.0", KEEP_THRESHOLD="1.045",
               RUN_DIR=str(run), EVAL_DIR=str(run / "attempt_3"), ATTEMPT_CAP="7200",
               PROMPT_OUT=str(run / ".prompt_3.txt"), GPU_IDS=gpu_ids, WORK_ROOT=str(work_root),
               GEAK_ROOT=str(geak), PYTHONDONTWRITEBYTECODE="1")
    return env, run


def _prompt(env):
    sh = os.path.join(V5_DOCS, "geakx", "stages", "optimize", "monokernel-layer", "prompt.sh")
    return subprocess.run(["bash", sh], capture_output=True, text=True, env=env, timeout=60)


def test_prompt_sh_resume_then_optimize(tmp_path):
    env, run = _prompt_env(tmp_path)
    r = _prompt(env)
    assert r.returncode == 0, r.stderr
    text = open(env["PROMPT_OUT"]).read()
    work = run / "mk" / "attn_moe"                      # layer_author.js slug(layer_kind)
    assert f"eval_dir     = {run}\n" in text and f"exp_root     = {run / 'attempt_3'}\n" in text
    assert "start_from   = (omit: resume from the verdict files)" in text and "gpu_ids      = 0,1 " in text
    assert f'verify final --work "{work}" --check-only' in text
    (work / "verdict").mkdir(parents=True)
    (work / "verdict" / "final.json").write_text(json.dumps({"ok": True, "accepted_from": "optimize"}))
    r = _prompt(env)
    assert r.returncode == 0, r.stderr
    text = open(env["PROMPT_OUT"]).read()
    assert "start_from   = optimize\n" in text and "final: ok=True no_verdict=None accepted_from=optimize" in text


@pytest.mark.parametrize("gpu_ids,frozen,why", [("2,3", "0,1", "frozen TP group"), ("0", "0", "needs exactly 2")])
def test_prompt_sh_refuses_wrong_group(tmp_path, gpu_ids, frozen, why):
    env, _ = _prompt_env(tmp_path, gpu_ids=gpu_ids, frozen=frozen)
    r = _prompt(env)
    assert r.returncode == 2 and why in r.stderr and not os.path.exists(env["PROMPT_OUT"])
