"""layer/interface (the written task interface) + layer/tools/check_interface.py (CPU).

(a) every real frozen task under the mk_skills runs dir passes (read only; skipped when the dir is absent);
(b) a fixture task (tests/fixtures/old_tasks/T13 + the family iface fixture) passes; the OLD fixtures fail exactly on
    the artefacts the new judge added (preflight record, router_tie samples);
(c) mutated copies fail with the expected problem;
(d) the validator imports no framework module (vllm / sglang / aiter).
"""
import ast
import glob
import importlib.util
import json
import os
import shutil
import subprocess
import sys

import pytest

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(LAYER, "tools", "check_interface.py")
SCHEMAS = os.path.join(LAYER, "interface", "schemas")
FIX = os.path.join(LAYER, "tests", "fixtures")
RUNS = os.environ.get("MK_RUNS_DIR", "/nfs/data/dev_ji/avo/monokernel_dev/_scratch/mk_skills/runs")
FRAMEWORKS = ("vllm", "sglang", "aiter")


def _ci():
    spec = importlib.util.spec_from_file_location("check_interface_t", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CI = _ci()


def _real_tasks():
    """Frozen tasks with verdict/ut.json ok true, outside snapshot / archive dirs and the *_dryrun stub runs."""
    if not os.path.isdir(RUNS):
        return []
    out = []
    for v in sorted(glob.glob(os.path.join(RUNS, "*", "*", "eval", "layers", "*", "verdict", "ut.json"))):
        t = os.path.dirname(os.path.dirname(v))
        parts = os.path.relpath(t, RUNS).split(os.sep)
        if any("snapshot" in p or "archive" in p or p.endswith("_dryrun") for p in parts):
            continue
        try:
            with open(v) as fh:
                if json.load(fh).get("ok") is True:
                    out.append(t)
        except (OSError, ValueError):
            continue
    return out


REAL = _real_tasks()


def _probs(rep):
    return [f"{p['where']}: {p['msg']}" for p in rep.problems]


# -- schemas are valid draft 2020-12 ----------------------------------------------------------------------------
def test_schemas_are_valid():
    import jsonschema
    names = sorted(os.listdir(SCHEMAS))
    assert len(names) >= 20
    for n in names:
        with open(os.path.join(SCHEMAS, n)) as fh:
            s = json.load(fh)
        jsonschema.Draft202012Validator.check_schema(s)
        assert s.get("additionalProperties") is True, f"{n}: hooks may add fields"


# -- (a) real frozen tasks --------------------------------------------------------------------------------------
@pytest.mark.parametrize("task", REAL or [pytest.param(None, marks=pytest.mark.skip(reason=f"no runs dir {RUNS}"))],
                         ids=lambda t: os.path.relpath(t, RUNS).split(os.sep + "eval")[0] if t else "none")
def test_real_task_passes(task):
    rep = CI.check_task(task)
    assert not rep.problems, _probs(rep)


def test_real_task_record_pt():
    """The .pt side on one real task (torch; ~1 GB memory-mapped)."""
    pytest.importorskip("torch")
    t = next((x for x in REAL if "/ut8/T13/" in x), None)
    if t is None:
        pytest.skip("no real T13 task")
    rep = CI.check_task(t, records=True)
    assert not rep.problems, _probs(rep)
    assert any(c.endswith(".pt") for c in rep.checked)


# -- (b) fixture tasks ------------------------------------------------------------------------------------------
def make_task(dst):
    """A complete task from fixtures/old_tasks/T13 (facts, cases, meta) + fixtures/family/iface_decoder_residual_1pool
    .json, with the mk.layer_task/1 keys and the preflight record the new judge requires."""
    src = os.path.join(FIX, "old_tasks", "T13")
    shutil.copytree(os.path.join(src, "facts"), os.path.join(dst, "facts"))
    shutil.copy(os.path.join(src, "cases.json"), os.path.join(dst, "cases.json"))
    os.makedirs(os.path.join(dst, "run"))
    shutil.copy(os.path.join(FIX, "family", "iface_decoder_residual_1pool.json"),
                os.path.join(dst, "run", "layer_iface.json"))
    with open(os.path.join(src, "meta.json")) as fh:
        meta = json.load(fh)
    meta.update(schema="mk.layer_task/1", phases=["decode"], family={"id": "decoder_residual_1pool", "sha256": "0" * 64},
                hooks={"module": "layer_hooks.py", "entries": ["locate", "probe_sequences"]}, judge={})
    _dump(os.path.join(dst, "meta.json"), meta)
    cs = _load(os.path.join(dst, "facts", "capture_summary.json"))
    cs["preflight"] = {"skipped": "fixture (no GPU)"}
    _dump(os.path.join(dst, "facts", "capture_summary.json"), cs)
    return dst


def _load(p):
    with open(p) as fh:
        return json.load(fh)


def _dump(p, d):
    with open(p, "w") as fh:
        json.dump(d, fh, indent=1)


@pytest.fixture()
def task(tmp_path):
    return make_task(str(tmp_path / "task"))


def test_fixture_task_passes(task):
    rep = CI.check_task(task)
    assert not rep.problems, _probs(rep)
    assert {"meta.json", "cases.json", "run/layer_iface.json", "facts/kv.json", "facts/steps.json"} <= set(rep.checked)


@pytest.mark.parametrize("row,extra", [("T13", []), ("T11", ["facts/router_tie.json"]),
                                       ("T15", ["facts/router_tie.json"])])
def test_old_fixture_tasks_fail_only_on_new_artefacts(row, extra):
    """OLD frozen tasks (facts + cases): only the records the new judge added are missing."""
    rep = CI.check_task(os.path.join(FIX, "old_tasks", row), only=["facts", "cases"])
    where = sorted({p["where"] for p in rep.problems})
    assert where == sorted(["facts/capture_summary.json"] + extra), _probs(rep)
    assert any("preflight" in p["msg"] for p in rep.problems)


# -- (c) mutations ----------------------------------------------------------------------------------------------
def _edit(task, rel, fn):
    p = os.path.join(task, rel)
    d = _load(p)
    fn(d)
    _dump(p, d)


def _kv0(d):
    return d["caches"][0]


MUTATIONS = [
    ("missing_required_key", "facts/kv.json", lambda d: _kv0(d).pop("block_size"), "'block_size' is a required"),
    ("renamed_key", "facts/steps.json", lambda d: d.__setitem__("step_list", d.pop("steps")),
     "'steps' is a required"),
    ("wrong_type", "facts/layer.json", lambda d: d.__setitem__("arg_roles", "act"), "is not of type 'array'"),
    ("unknown_role", "facts/layer.json", lambda d: d["arg_roles"].__setitem__(0, "tokens"), "is not one of"),
    ("bad_value_format", "facts/kv.json", lambda d: _kv0(d).__setitem__("value_format", "int4"), "does not match"),
    ("iface_page_size", "facts/kv.json", lambda d: _kv0(d).update(block_size=32, entries_per_block=32),
     "page_size 16 != facts/kv.json block_size 32"),
    ("epb_x_tpe", "facts/kv.json", lambda d: _kv0(d).__setitem__("tokens_per_entry", 2),
     "entries_per_block 16 x tokens_per_entry 2 != block_size 16"),
    ("page_shape", "facts/kv.json", lambda d: _kv0(d).__setitem__("page_shape", [2, 32, 512]),
     "is no dim of page_shape"),
    ("iface_pool_path", "run/layer_iface.json", lambda d: d["pools"][0].__setitem__("path", "attn"),
     "is not a facts/kv.json cache path"),
    ("n_steps", "facts/steps.json", lambda d: d["steps"].pop(), "n_steps 35 != len(steps) 34"),
    ("case_sig", "cases.json", lambda d: d["layer_cases"][0].__setitem__("sig", "w9_ctx1"),
     "have no captured step"),
    ("tp", "meta.json", lambda d: d.__setitem__("tp", 4), "multi_rank.tp 2 != meta.tp 4"),
    ("buckets", "meta.json", lambda d: d.__setitem__("context_buckets", [1024, 4096]), "no run at meta.context_buckets"),
    ("family", "meta.json", lambda d: d["family"].__setitem__("id", "linear_state_decoder"), "!= meta.family.id"),
    ("index_sets", "meta.json", lambda d: d.__setitem__("index_sets", {"x": {"width": 1}}), "declaration != meta.index_sets"),
    ("lite", "meta.json", lambda d: d.__setitem__("ut_mode", "dump"), "'lite' was expected"),
    ("sglang_capture", "meta.json", lambda d: d["framework"].__setitem__("name", "sglang"),
     "facts/sglang_capture.json: missing"),
    ("router_tie", "meta.json", lambda d: d.setdefault("compare", {}).__setitem__("router", {"tie_rel": 0.1}),
     "facts/router_tie.json: missing"),
    ("verify_needed", "meta.json", lambda d: d.update(phases=["decode", "target_verify"]) or
     d["mt"].__setitem__("phases", ["decode", "target_verify"]), "facts/verify.json: missing"),
]


@pytest.mark.parametrize("name,rel,fn,want", MUTATIONS, ids=[m[0] for m in MUTATIONS])
def test_mutation_fails(task, name, rel, fn, want):
    _edit(task, rel, fn)
    rep = CI.check_task(task)
    assert any(want in f"{p['where']}: {p['msg']}" for p in rep.problems), _probs(rep)


def test_missing_fact_file(task):
    os.remove(os.path.join(task, "facts", "workload.json"))
    rep = CI.check_task(task)
    assert "facts/workload.json: missing (required: ut_gates.facts_check FACT_FILES)" in _probs(rep)


def test_verify_fact_without_phase(task):
    _dump(os.path.join(task, "facts", "verify.json"), {"schema": "mk.facts/1"})
    rep = CI.check_task(task)
    assert any("declares no target_verify phase" in p for p in _probs(rep))


def test_record_json_consistency(task):
    key = CI.current_cache_key(task)
    assert key
    os.makedirs(os.path.join(task, "cache"))
    rec = {"key": key, "rank": 0, "n_steps": 34, "manifest": "0" * 64, "tp": 2}
    _dump(os.path.join(task, "cache", f"ref.rank0.{key[:20]}.json"), rec)
    rep = CI.check_task(task)
    got = _probs(rep)
    assert any("n_steps 34 != facts/steps.json 35" in p for p in got), got
    assert any("manifest sha != sha of cases.json" in p for p in got), got
    assert any("rank(s) [1]" in w["msg"] for w in rep.warnings)


def test_cli_exit_codes_and_json(task, tmp_path):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-B", TOOL, "--task", task, "--json"], capture_output=True, text=True,
                       env=env, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads(r.stdout)["ok"] is True
    _edit(task, "facts/kv.json", lambda d: _kv0(d).pop("page_shape"))
    r = subprocess.run([sys.executable, "-B", TOOL, "--task", task], capture_output=True, text=True, env=env,
                       timeout=120)
    assert r.returncode == 1 and "PROBLEM facts/kv.json" in r.stdout
    r = subprocess.run([sys.executable, "-B", TOOL, "--task", str(tmp_path / "nope")], capture_output=True,
                       text=True, env=env, timeout=120)
    assert r.returncode == 2


# -- (d) no framework import ------------------------------------------------------------------------------------
def test_tool_source_imports_no_framework():
    tree = ast.parse(open(TOOL).read())
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            names.add(n.module.split(".")[0])
    assert not names & set(FRAMEWORKS), names


GUARD = r"""
import sys, importlib.abc, runpy
seen = []
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {fws!r}:
            seen.append(name)
            raise ImportError("framework import forbidden: " + name)
sys.meta_path.insert(0, Block())
sys.argv = [{tool!r}, "--task", {task!r}, "--json"] + {extra!r}
try:
    runpy.run_path({tool!r}, run_name="__main__")
except SystemExit as e:
    code = e.code
print("SEEN", seen, "CODE", code)
"""


@pytest.mark.parametrize("extra", [[], ["--records"]])
def test_validator_imports_no_framework(task, tmp_path, extra):
    """A fake vllm / sglang / aiter package that raises on import sits first on the path, and a meta-path guard
    records every attempt: the validator must never try."""
    fake = tmp_path / "fake"
    for fw in FRAMEWORKS:
        (fake / fw).mkdir(parents=True)
        (fake / fw / "__init__.py").write_text(f"raise ImportError('fake {fw} imported')\n")
    os.makedirs(os.path.join(task, "cache"))
    key = CI.current_cache_key(task)
    _dump(os.path.join(task, "cache", f"ref.rank0.{key[:20]}.json"),
          {"key": key, "rank": 0, "n_steps": 35, "manifest": "x", "tp": 2})
    code = GUARD.format(fws=set(FRAMEWORKS), tool=TOOL, task=task, extra=extra)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(fake))
    r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, env=env, timeout=300,
                       cwd=str(tmp_path))
    assert "SEEN [] CODE" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
