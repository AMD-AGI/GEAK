"""MKSLIM WP-D2b: the layer-contract tools are framework-neutral; framework internals are labelled examples
(``skills/layer-contract/examples/<fw>/``, tools/fw_examples.py). A renamed / missing framework module breaks only the
example: the draft reports it as a problem naming the example and its label, never crashes (CPU)."""
import ast
import glob
import json
import os
import re
import subprocess
import sys
import textwrap

LA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(LA, "skills", "layer-contract", "tools")
EXAMPLES = os.path.join(LA, "skills", "layer-contract", "examples")
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
KUT_EXEC = {"fw_vllm.py", "fw_sglang.py", "ut_contract.py", "mt_cases.py"}     # execute the kernel-ut examples
FW_RE = re.compile(r"^(vllm|sglang|aiter|flashinfer)(\.|$)")
FW_PATH_RE = re.compile(r"\b(vllm|sglang|aiter|flashinfer)\.[a-z_]+")


def _py(code, env=None):
    return subprocess.run([sys.executable, "-B", "-c", code], cwd=TOOLS, env=env or ENV, capture_output=True,
                          text=True, timeout=300)


def _docstrings(tree):
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body and \
                isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant):
            out.add(id(n.body[0].value))
    return out


def test_tools_name_no_framework_module():
    """No tool imports a framework / kernel library or holds a framework module path in code (docstrings and
    comments may cite sources); the kernel-ut executing stubs are kernel-ut's."""
    bad = []
    for p in sorted(glob.glob(os.path.join(TOOLS, "*.py"))):
        if os.path.basename(p) in KUT_EXEC:
            continue
        tree = ast.parse(open(p).read())
        docs = _docstrings(tree)
        for n in ast.walk(tree):
            names = []
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module:
                names = [n.module]
            elif isinstance(n, ast.Call) and getattr(n.func, "attr", None) in ("find_spec", "import_module") \
                    and n.args and isinstance(n.args[0], ast.Constant):
                names = [str(n.args[0].value)]
            bad += [f"{os.path.basename(p)}:{n.lineno}: import {x}" for x in names if FW_RE.match(x)]
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs \
                    and FW_PATH_RE.search(n.value):
                bad.append(f"{os.path.basename(p)}:{n.lineno}: {n.value[:80]!r}")
    assert not bad, "\n".join(bad)


def test_examples_are_labelled():
    files = sorted(glob.glob(os.path.join(EXAMPLES, "*", "*.py")))
    assert files
    for p in files:
        fw = os.path.basename(os.path.dirname(p))
        assert os.path.basename(p).split("_" + fw)[0] and ("_" + fw) in os.path.basename(p), p
        tree = ast.parse(open(p).read())
        label = [n for n in tree.body if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "WRITTEN_FOR" for t in n.targets)]
        assert label, f"{p}: no WRITTEN_FOR"
        val = ast.literal_eval(label[0].value)
        assert isinstance(val, dict) and val.get(fw), f"{p}: WRITTEN_FOR names no {fw} version"


def test_dsv4_tool_is_the_example():
    code = ("import sys, json, types; sys.path.insert(0, '.'); import contract_sgl_dsv4 as M; "
            "print(json.dumps(sorted({f.__code__.co_filename for f in vars(M).values() "
            "if isinstance(f, types.FunctionType)})))")
    r = _py(code)
    assert r.returncode == 0, r.stderr[-1500:]
    assert json.loads(r.stdout) == [os.path.join(EXAMPLES, "sglang", "dsv4_sglang_5d9c956f8e.py")]


DRIFT_CALL = textwrap.dedent('''
    import sys, json; sys.path.insert(0, '.')
    import contract_draft as CD
    f = CD._framework_facts("sglang", {"framework": "sglang"}, "/nonexistent", {}, {})
    rep = {"problems": []}
    CD._framework_report("report_stages", f, [], rep)
    CD._framework_report("report_coverage", f, [], rep)
    print(json.dumps(rep["problems"]))
''')


def _drift(tmp_path, body):
    d = tmp_path / "fw"
    d.mkdir()
    (d / "draft_facts_sglang.py").write_text(textwrap.dedent(body))
    r = _py(DRIFT_CALL, env=dict(ENV, MK_CONTRACT_FW_DIR=str(d)))
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    return json.loads(r.stdout.strip().splitlines()[-1]), str(d / "draft_facts_sglang.py")


def test_renamed_framework_module_breaks_only_the_example(tmp_path):
    """A framework module the example reads was renamed (the call fails): one draft problem naming the example
    and the version it was written for; the neutral draft code goes on."""
    probs, p = _drift(tmp_path, '''
        WRITTEN_FOR = {"sglang": "fake-0.0 (test)"}
        def framework_facts(cd, facts, task, meta, cfg, reference_pt=None):
            import sglang.srt.renamed_layout_for_this_test   # noqa: F401
            return facts
    ''')
    assert len(probs) == 1 and p in probs[0] and "fake-0.0 (test)" in probs[0] and "ModuleNotFoundError" in probs[0], probs


def test_example_failing_at_import_is_a_problem(tmp_path):
    probs, p = _drift(tmp_path, '''
        from sglang.srt.renamed_layout_for_this_test import ServerArgs   # noqa: F401
        WRITTEN_FOR = {"sglang": "fake-0.0 (test)"}
    ''')
    assert len(probs) == 1 and p in probs[0] and "import failed" in probs[0], probs


def test_no_example_for_a_framework_is_a_problem():
    code = ("import sys, json; sys.path.insert(0, '.'); import contract_draft as CD; "
            "print(json.dumps(CD._framework_facts('someframework', {}, '/nonexistent', {}, {})"
            ".get('framework_example_problems')))")
    r = _py(code)
    assert r.returncode == 0, r.stderr[-1500:]
    assert "no draft_facts example for framework 'someframework'" in json.loads(r.stdout)[0]


def test_dsv4_registry_loads_from_the_proven_rev():
    """MKSLIM3 WP-T2: kernel-ut retired ``sgl_dsv4.py`` from its tree (MKSLIM2 WP-D1); the DSv4 example still decides
    the opt-in of every SGLang task that declares a layer harness, so it reads the proven bytes (vendor_hooks
    PROVEN_REV) instead of failing the whole SGLang draft_facts example."""
    code = ("import sys, json; sys.path.insert(0, '.'); import fw_examples as FX; "
            "m = FX.load('sglang', 'dsv4')._registry(); print(json.dumps([m.__file__, list(m.MODEL_TYPES)]))")
    r = _py(code)
    assert r.returncode == 0, r.stderr[-1500:]
    f, types_ = json.loads(r.stdout.strip().splitlines()[-1])
    assert types_ == ["deepseek_v4"] and ("sgl_dsv4.py" in f), f
    f2 = _py("import sys, json; sys.path.insert(0, '.'); import contract_draft as CD; "
               "f = CD._framework_facts('sglang', {'framework': 'sglang', 'meta': {'layer_harness': 'x'}}, "
               "'/nonexistent', {'layer_harness': 'cases_sglang_mt'}, {}); "
               "print(json.dumps(f.get('framework_example_problems')))")
    assert f2.returncode == 0, f2.stderr[-1500:]
    assert json.loads(f2.stdout.strip().splitlines()[-1]) is None, f2.stdout[-1500:]


# -- MKSLIM3 WP-T2: version drift of the vLLM draft facts (fake vLLM 0.99 / SGLang 0.9 first on sys.path) ----------

FAKE_FW = {
    "vllm/__init__.py": "__version__ = '0.99.0+gdeadbee'\n",
    "vllm/config/__init__.py": "", "vllm/config/compilation.py": "class CompileConfig:\n    pass\n",
    "sglang/__init__.py": "__version__ = '0.9.0'\n",
    "sglang/srt/__init__.py": "", "sglang/srt/server_args.py": "class ServerArgsV2:\n    pass\n",
}
# vLLM 0.99 logs its compile config under new keys (no 'mode': <CompilationMode.X> / 'cudagraph_mode': <CUDAGraphMode.X>)
DRIFT_LOG = "(EngineCore pid=1) INFO compilation_config={'compile_mode': 'full', 'graph_capture': 'decode_only'}\n"
DRIFT_FACTS = textwrap.dedent('''
    import sys, json, glob, os, importlib; sys.path.insert(0, '.')
    def _ver(m):
        try:
            return getattr(importlib.import_module(m), '__version__', None)
        except ImportError:
            return None
    vers = [_ver(m) for m in ('vllm', 'sglang')]
    mods = sorted(os.path.basename(p)[:-3] for p in glob.glob('*.py'))
    imported = {}
    for m in mods:
        try:
            importlib.import_module(m); imported[m] = 'ok'
        except Exception as e:
            imported[m] = type(e).__name__
    import contract_draft as CD
    out = {}
    for fw, task in json.loads(sys.argv[1]).items():
        f = CD.collect_facts(task)
        _s, _c, rep = CD.build_stages(f)
        out[fw] = {"golden": f.get("golden"), "problems": rep["problems"]}
    print(json.dumps({"versions": vers, "imported": imported, "out": out}))
''')


def _drift_tasks(tmp_path, log):
    tasks = {}
    for fw, ver in (("vllm", "0.99.0+gdeadbee"), ("sglang", "0.9.0")):
        ev = tmp_path / fw / "eval"
        (ev / "layers" / "t").mkdir(parents=True)
        (ev / "layers" / "t" / "meta.json").write_text(json.dumps(
            {"framework": {"name": fw, "version": ver}, "regime": {"engine": {"enforce_eager": False}}}))
        if log:
            (ev / "capture" / "t").mkdir(parents=True)
            (ev / "capture" / "t" / "server.log").write_text(log)
        tasks[fw] = str(ev / "layers" / "t")
    return tasks


def _drift_run(tmp_path, fake, log):
    root = tmp_path / "fake_fw"
    if fake:
        for rel, body in FAKE_FW.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body)
    env = dict(ENV, PYTHONPATH=str(root) + (os.pathsep + ENV["PYTHONPATH"] if ENV.get("PYTHONPATH") else ""))
    r = subprocess.run([sys.executable, "-B", "-c", DRIFT_FACTS, json.dumps(_drift_tasks(tmp_path / "t", log))],
                       cwd=TOOLS, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_version_drift_breaks_only_the_vllm_draft_facts_example(tmp_path):
    """A moved vLLM (0.99: the compile config logged under new keys) and SGLang (0.9) first on sys.path: every tool
    imports exactly as without them, and the ONLY thing that reports UNKNOWN_INTERFACE is the labelled example
    examples/vllm/draft_facts_vllm.py (one draft problem naming it and its WRITTEN_FOR label); the neutral draft code
    goes on with the compile facts unknown (None), never guessed. The same log under the SGLang task (whose example
    owns its golden: eager capture) reports nothing."""
    drift = _drift_run(tmp_path / "a", True, DRIFT_LOG)
    base = _drift_run(tmp_path / "b", False, "")
    assert drift["versions"] == ["0.99.0+gdeadbee", "0.9.0"]
    assert drift["imported"] == base["imported"] and set(drift["imported"].values()) == {"ok"}, drift["imported"]
    unk = [(fw, p) for fw, o in drift["out"].items() for p in o["problems"] if "UNKNOWN_INTERFACE" in p]
    ex = os.path.join(EXAMPLES, "vllm", "draft_facts_vllm.py")
    assert len(unk) == 1 and unk[0][0] == "vllm" and ex in unk[0][1] and "written for vllm 0.32.1rc1" in unk[0][1], unk
    g = drift["out"]["vllm"]["golden"]
    assert g["source"] == "server.log compilation_config" and g["inductor"] is None and g["cudagraph"] is None, g
    assert drift["out"]["sglang"]["golden"]["source"].startswith("sglang capture"), drift["out"]["sglang"]
    assert not any("UNKNOWN_INTERFACE" in p for o in base["out"].values() for p in o["problems"]), base["out"]


def test_vllm_draft_facts_adapted_copy_wins(tmp_path):
    """MK_CONTRACT_FW_DIR: an adapted copy of the vLLM draft facts (here: reads 0.99's 'compile_mode') replaces the
    shipped example for every reading it defines; the shipped one is untouched."""
    d = tmp_path / "fw"
    d.mkdir()
    src = open(os.path.join(EXAMPLES, "vllm", "draft_facts_vllm.py")).read()
    src = src.replace('WRITTEN_FOR = {"vllm": "0.32.1rc1', 'WRITTEN_FOR = {"vllm": "0.99.0 (test copy) 0.32.1rc1', 1)
    src += textwrap.dedent('''
        _MODE_RE = r"'compile_mode':\\s*'(\\w+)'"
        _CG_RE = r"'graph_capture':\\s*'(\\w+)'"
        def golden(regime, log_text):
            import re
            ln = [x for x in log_text.splitlines() if "compilation_config=" in x][-1]
            return {"inductor": re.search(_MODE_RE, ln).group(1) == "full", "cudagraph": True, "source": "copy"}
    ''')
    (d / "draft_facts_vllm.py").write_text(src)
    tasks = _drift_tasks(tmp_path / "t", DRIFT_LOG)
    code = ("import sys, json; sys.path.insert(0, '.'); import contract_draft as CD; "
            f"f = CD.collect_facts({tasks['vllm']!r}); print(json.dumps([f['golden'], f.get('framework_example_problems')]))")
    r = _py(code, env=dict(ENV, MK_CONTRACT_FW_DIR=str(d)))
    assert r.returncode == 0, r.stderr[-1500:]
    g, probs = json.loads(r.stdout.strip().splitlines()[-1])
    assert g == {"inductor": True, "cudagraph": True, "source": "copy"} and probs is None, (g, probs)


def test_sglang_ref_family_is_the_example(tmp_path):
    """MKSLIM3 WP-T2: the SGLang sparse latent attention reference family is the labelled example (it registers
    attn_sparse_latent_sgl:attn); a broken adapted copy leaves the stage without an emitter and the Gap names it."""
    code = ("import sys, json; sys.path.insert(0, '.'); import contract_ref_emit as RE; RE._load_families(); "
            "fn = RE.FAMILIES.get(('attn_sparse_latent_sgl', 'attn')); "
            "g = None\ntry:\n    RE.emit_stage(type('C', (), {'specs': {'attn': {'recipe': 'attn_sparse_latent_sgl'}}})(), 'x')\n"
            "except RE.Gap as e:\n    g = str(e)\n"
            "print(json.dumps([fn.__code__.co_filename if fn else None, RE.FAMILY_PROBLEMS, g]))")
    r = _py(code)
    assert r.returncode == 0, r.stderr[-1500:]
    f, probs, _g = json.loads(r.stdout.strip().splitlines()[-1])
    assert f == os.path.join(EXAMPLES, "sglang", "ref_family_sglang_5d9c956f8e.py") and probs == [], (f, probs)
    d = tmp_path / "fw"
    d.mkdir()
    (d / "ref_family_sglang_test.py").write_text("from contract_ref_emit_attn import renamed_helper_for_this_test\n")
    code2 = code.replace("'x')", "'attn')")
    r = _py(code2, env=dict(ENV, MK_CONTRACT_FW_DIR=str(d)))
    assert r.returncode == 0, r.stderr[-1500:]
    f, probs, g = json.loads(r.stdout.strip().splitlines()[-1])
    assert f is None and len(probs) == 1 and "ref_family_sglang_test.py" in probs[0], (f, probs)
    assert "framework family examples failed" in g and "ref_family_sglang_test.py" in g, g
