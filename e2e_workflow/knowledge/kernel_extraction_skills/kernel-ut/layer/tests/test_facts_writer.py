"""layer/examples/shared/hooks/facts_writer.py (unpinned method; OLD facts.migrate + the capture's writer, MKUT8 skill
gap: no example wrote facts/, so `mkut run --step capture` failed "facts missing" on every framework).

CPU only: the capture guard (never in the cold verify / repro / preflight builds or on a locked task: T07), the
preflight record kept across the rewrite, prefix_topk.json (T11), the state-layout merge (T16), and that the shims
call it from setup. migrate() itself is OLD's body (test_examples checks it line by line against OLD)."""
import ast
import filecmp
import importlib.util
import json
import os
import sys

import pytest

import example_hooks

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(LAYER, "examples")
SHIMS = ("decoder_residual_1pool/vllm_mt/layer_hooks.py", "decoder_residual_1pool/sglang_mt/layer_hooks.py",
         "decoder_attn_indexer_2pool/vllm_mt/layer_hooks.py", "dsv4_hc_unfused_sglang/sglang_mt/layer_hooks.py")
GUARD_ENV = ("MK_UT_LITE_GENERATE", "MK_COLD_VERIFY", "MK_UT_LITE_CACHE_DIR", "MK_FACTS_WRITE", "MK_PREFIX_FACTS")


@pytest.fixture()
def fw(monkeypatch):
    for k in GUARD_ENV:
        monkeypatch.delenv(k, raising=False)
    spec = importlib.util.spec_from_file_location("_t_facts_writer", os.path.join(example_hooks.hooks_dir("vllm"),
                                                                                  "facts_writer.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    yield m
    sys.modules.pop(spec.name, None)


@pytest.fixture()
def task(tmp_path):
    t = tmp_path / "task"
    for d in ("facts", "mk_ut", "cache"):
        (t / d).mkdir(parents=True)
    (t / "meta.json").write_text(json.dumps({"tp": 2}))
    return t


def test_copies_identical():
    """One source (examples/shared/hooks/facts_writer.py) vendored into both frameworks' hooks/."""
    src = os.path.join(EX, "shared", "hooks", "facts_writer.py")
    assert example_hooks.vh().sources("vllm")["facts_writer.py"] == src == \
        example_hooks.vh().sources("sglang")["facts_writer.py"]
    for fw in ("vllm", "sglang"):
        assert filecmp.cmp(os.path.join(example_hooks.hooks_dir(fw), "facts_writer.py"), src, shallow=False)


def test_guard(fw, task, monkeypatch):
    assert fw.capture_skip_reason(str(task)) == "not generation mode"
    monkeypatch.setenv("MK_UT_LITE_GENERATE", "1")
    assert fw.capture_skip_reason(str(task)) is None
    assert fw.capture_writes_facts(str(task)) and os.environ["MK_PREFIX_FACTS"] == "1"
    for k, v in (("MK_COLD_VERIFY", "1"), ("MK_UT_LITE_CACHE_DIR", "/x"), ("MK_FACTS_WRITE", "0")):
        monkeypatch.setenv(k, v)
        assert fw.capture_skip_reason(str(task)), k
        monkeypatch.delenv(k)
    (task / "verdict").mkdir()
    (task / "verdict" / "ut.inputs.json").write_text("{}")
    assert "locked" in fw.capture_skip_reason(str(task))


def test_pinned_facts_lazy_build_never_writes(fw, task, monkeypatch):
    """MKE2E T05: a copied task without cache/ rebuilt its reference lazily in `run --step smoke` (generation mode,
    unlocked, writable) and the shim rewrote the facts `generate` had pinned -> static "integrity: facts". After
    generate only a changed generator (a re-capture) or MK_FACTS_WRITE=1 rewrites them."""
    import shutil
    for f in ("integrity.py", "synth_ref.py", "CONSTANTS.json"):
        shutil.copy(os.path.join(LAYER, "judge", f), task / "mk_ut" / f)
    (task / "hooks").mkdir()
    (task / "hooks" / "h.py").write_text("X = 1\n")
    (task / "layer_hooks.py").write_text("def setup(*a): pass\n")
    (task / "cases.json").write_text("{}")
    integ = fw._synth_ref(str(task))._integrity()
    pins = {r: integ.sha256_path(str(task / r)) for r in ("layer_hooks.py", "hooks", "cases.json", "facts")}
    (task / "meta.json").write_text(json.dumps({"tp": 2, "integrity": pins}))
    monkeypatch.setenv("MK_UT_LITE_GENERATE", "1")
    assert "lazy" in fw.capture_skip_reason(str(task))
    monkeypatch.setattr(fw, "migrate", lambda *a, **k: pytest.fail("migrate ran in a lazy rebuild"))
    assert fw.write_capture_facts(str(task), 0, 2) is None
    assert not fw.capture_writes_facts(str(task)) and "MK_PREFIX_FACTS" not in os.environ
    monkeypatch.setenv("MK_FACTS_WRITE", "1")                             # deliberate re-capture
    assert fw.capture_skip_reason(str(task)) is None
    monkeypatch.delenv("MK_FACTS_WRITE")
    (task / "hooks" / "h.py").write_text("X = 2\n")                       # generator changed: a re-capture
    assert fw.capture_skip_reason(str(task)) is None
    (task / "meta.json").write_text(json.dumps({"tp": 2}))                # first capture: nothing pinned yet
    assert fw.capture_skip_reason(str(task)) is None


def test_cold_verify_never_writes(fw, task, monkeypatch):
    monkeypatch.setenv("MK_UT_LITE_GENERATE", "1")
    monkeypatch.setenv("MK_COLD_VERIFY", "1")
    monkeypatch.setattr(fw, "migrate", lambda *a, **k: pytest.fail("migrate ran in a cold verify"))
    assert fw.write_capture_facts(str(task), 0, 2) is None
    assert not fw.capture_writes_facts(str(task)) and "MK_PREFIX_FACTS" not in os.environ
    assert os.listdir(task / "facts") == []


def _fake_sr(refs):
    class SR:
        @staticmethod
        def cached(task, meta, r):
            return refs[r]

        @staticmethod
        def cache_dir(task):
            return os.path.join(task, "cache")
    return SR


def test_capture_writes_and_keeps_preflight(fw, task, monkeypatch):
    monkeypatch.setenv("MK_UT_LITE_GENERATE", "1")
    pf = {"skipped": "an MT task"}
    (task / "facts" / "capture_summary.json").write_text(json.dumps({"preflight": pf, "old": 1}))
    refs = [{"steps": []}, {"steps": []}]
    monkeypatch.setattr(fw, "_synth_ref", lambda t: _fake_sr(refs))

    def migrate(t, refs=None, **kw):
        assert len(refs) == 2
        fw._write_json(os.path.join(t, "facts", "capture_summary.json"), {"kv_caches": []})
        fw._write_json(os.path.join(t, "facts", "kv.json"), {"caches": [{"key": "m.linear_attn",
                                                                         "path": "linear_attn"}]})
        return {"ok": True, "written": ["capture_summary", "kv"]}
    monkeypatch.setattr(fw, "migrate", migrate)
    (task / "cache" / "state_layout.rank0.json").write_text(json.dumps(
        {"states": [{"dtype": "torch.bfloat16", "shape": [3, 8], "offset": 0, "bytes": 48}]}))
    assert fw.write_capture_facts(str(task), 1, 2) is None          # only rank 0 writes
    got = fw.write_capture_facts(str(task), 0, 2)
    assert got == ["capture_summary", "kv"]
    cs = json.loads((task / "facts" / "capture_summary.json").read_text())
    assert cs == {"kv_caches": [], "preflight": pf}
    kv = json.loads((task / "facts" / "kv.json").read_text())
    assert kv["caches"][0]["state_layout"][0]["shape"] == [3, 8]
    assert not (task / "reference_io").exists()


def test_prefix_topk_fact(fw, task):
    meta = {"prefix_topk": {"rule": "r", "version": "1"}}
    (task / "cases.json").write_text(json.dumps({"generator": {"prefix_topk": {"src_sha256": "abc"}}}))
    st = {"rule": "r", "version": "1", "src_sha256": "abc", "index_topk": 2048, "owners": [0], "layers": {0: [1]}}
    f = fw.prefix_topk_fact(str(task), meta, [{"mk_prefix_topk": st}, {"mk_prefix_topk": st}])
    assert f["declaration"] == meta["prefix_topk"] and sorted(f["ranks"]) == ["0", "1"]
    assert f["ranks"]["0"]["layers"] == {"0": [1]}
    assert fw.prefix_topk_fact(str(task), {}, [{}]) is None
    with pytest.raises(RuntimeError, match="no mk_prefix_topk stamp"):
        fw.prefix_topk_fact(str(task), meta, [{}])


def test_state_layout_needs_one_cache(fw):
    kv = {"caches": [{"key": "a", "path": "a"}, {"key": "b", "path": "b"}]}
    with pytest.raises(RuntimeError):
        fw.merge_state_layout(kv, {"states": [{}]})
    assert fw.merge_state_layout(kv, {"states": [{"x": 1}], "path": "b"})["caches"][1]["state_layout"] == [{"x": 1}]


@pytest.mark.parametrize("rel", SHIMS)
def test_shims_call_the_writer_from_setup(rel):
    with open(example_hooks.shim(rel)) as fh:
        tree = ast.parse(fh.read())
    setup = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "setup")
    calls = {n.func.attr for n in ast.walk(setup) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert {"capture_writes_facts", "write_capture_facts", "setup"} <= calls, calls
