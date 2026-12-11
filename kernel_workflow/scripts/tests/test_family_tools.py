"""Offline cases for family_tools.py and geak_dispatch.py (docs/config_aware_shared_strategies.md).
No GPU work: artifacts are tiny pure-Python callables."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)
import family_tools as ft  # noqa: E402
import geak_dispatch as gd  # noqa: E402

KERNEL = "import math\n\ndef gemm(x, scale=2):\n    return math.floor(x * scale)\n"


def sha(b):
    return hashlib.sha256(b).hexdigest()


@pytest.fixture
def ws(tmp_path):
    w = tmp_path / "ws"
    (w / "baseline_src").mkdir(parents=True)
    (w / "baseline_src" / "gemm.py").write_text("def gemm(x):\n    return x\n")
    (w / "unittest.py").write_text("print('oracle')\n")
    (w / "helpers.py").write_text("X = 1\n")
    (w / "gemm.py").write_bytes(KERNEL.encode())
    return w


def run(capsys, *argv):
    code = ft.main(list(argv))
    out, err = capsys.readouterr()
    return code, out.strip(), err.strip()


def test_export_copies_a_self_contained_file(ws, tmp_path, capsys):
    out_dir = tmp_path / "art"
    code, out, err = run(capsys, "export", "--workspace", str(ws), "--source-path", "gemm.py", "--entrypoint", "gemm",
                         "--out-dir", str(out_dir), "--build-identity", '{"language": "triton"}')
    assert code == 0, err
    rec = json.loads(out)
    assert rec["source_path"] == "gemm.py" and rec["entrypoint"] == "gemm"
    assert rec["source_digest"] == sha(KERNEL.encode()) and rec["build_identity"]["language"] == "triton"
    assert rec["build_identity"]["environment"]["python"] == ft.platform.python_version()
    assert (out_dir / "gemm.py").read_bytes() == KERNEL.encode()
    assert json.loads((out_dir / "artifact.json").read_text()) == rec


@pytest.mark.parametrize("source,why", [
    ("from . import helpers\ndef gemm(x):\n    return x\n", "relative import"),
    ("import helpers\ndef gemm(x):\n    return x\n", "workspace-local module 'helpers'"),
    ("from helpers import X\ndef gemm(x):\n    return X\n", "workspace-local module 'helpers'"),
    ("def other(x):\n    return x\n", "entrypoint 'gemm' is not defined"),
    ("def gemm(x:\n", "does not parse"),
])
def test_export_refuses_a_non_portable_file(ws, tmp_path, capsys, source, why):
    (ws / "gemm.py").write_text(source)
    code, out, err = run(capsys, "export", "--workspace", str(ws), "--source-path", "gemm.py", "--entrypoint", "gemm",
                         "--out-dir", str(tmp_path / "art"))
    assert code == 2 and out == "" and why in err
    assert not (tmp_path / "art" / "gemm.py").exists()


@pytest.mark.parametrize("rel", ["/abs/gemm.py", "../gemm.py", "baseline_src/gemm.py", "reference_io.pt"])
def test_source_path_must_be_an_editable_relative_path(ws, tmp_path, capsys, rel):
    code, _, err = run(capsys, "export", "--workspace", str(ws), "--source-path", rel, "--entrypoint", "gemm",
                       "--out-dir", str(tmp_path / "art"))
    assert code == 2 and "FAMILY_TOOLS_ERROR" in err


def test_export_refuses_an_unknown_adapter(ws, tmp_path, capsys):
    code, _, err = run(capsys, "export", "--workspace", str(ws), "--source-path", "gemm.py", "--entrypoint", "gemm",
                       "--out-dir", str(tmp_path / "art"), "--adapter", "hip_library")
    assert code == 2 and "no export adapter" in err


def test_replay_rejects_wrong_digest_and_protected_source(ws, tmp_path, capsys):
    art = tmp_path / "k.py"
    art.write_text(KERNEL + "# tuned\n")
    digest = sha(art.read_bytes())
    args = ("run-bound", "--file", str(art), "--workspace", str(ws), "--entrypoint", "gemm",
            "--receipt", str(tmp_path / "receipt.json"))
    command = ("--", sys.executable, "unittest.py")
    code, _, err = run(capsys, *args, "--digest", "0" * 64, "--source-path", "gemm.py", *command)
    assert code == 2 and "does not match" in err
    code, _, err = run(capsys, *args, "--digest", digest, "--source-path", "baseline_src/gemm.py", *command)
    assert code == 2 and "frozen oracle" in err
    assert (ws / "baseline_src" / "gemm.py").read_text() == "def gemm(x):\n    return x\n"


def test_oracle_digest_tracks_the_oracle_not_the_candidate(ws, tmp_path):
    cmd = tmp_path / "COMMANDMENT.md"
    cmd.write_text("CORRECTNESS: python3 unittest.py\n")
    d0 = ft.oracle_digest(cmd, ws)
    (ws / "gemm.py").write_text("def gemm(x):\n    return 0\n")
    assert ft.oracle_digest(cmd, ws) == d0
    (ws / "baseline_src" / "gemm.py").write_text("def gemm(x):\n    return 1\n")
    d1 = ft.oracle_digest(cmd, ws)
    assert d1 != d0
    cmd.write_text("CORRECTNESS: python3 unittest.py --strict\n")
    assert ft.oracle_digest(cmd, ws) != d1


def manifest(tmp_path, body=KERNEL, **extra):
    d = tmp_path / "fam"
    (d / "artifacts" / "m4.final").mkdir(parents=True)
    f = d / "artifacts" / "m4.final" / "gemm.py"
    f.write_bytes(body.encode())
    m = {
        "schema_version": 1, "workload_id": "gemm", "revision": 2,
        "artifacts": [{"artifact_id": "a1", "path": "artifacts/m4.final/gemm.py", "abs_path": "/nonexistent/gemm.py",
                       "source_path": "gemm.py", "entrypoint": "gemm", "source_digest": sha(KERNEL.encode())}],
        "entries": [{"family_id": "gemm", "target": "gfx942", "contract": {"semantics": None, "graph": None},
                     "signature": [4, 2048, 1024], "artifact_id": "a1", "config_id": "m4"}],
        "fallback": {"callable": "math:sqrt", "contract": {}},
    }
    m.update(extra)
    p = d / "dispatch_manifest.json"
    p.write_text(json.dumps(m))
    return p


def test_dispatch_resolves_an_exact_entry_and_verifies_the_artifact(tmp_path):
    d = gd.Dispatcher(manifest(tmp_path))
    fn = d.resolve("gemm", "gfx942", {}, [4, 2048, 1024])
    assert fn(3) == 6 and d.revision == 2
    assert d.resolve("gemm", "gfx942", {"semantics": None}, (4, 2048, 1024)) is fn
    import math
    assert d.resolve("gemm", "gfx942", {}, [8, 2048, 1024]) is math.sqrt
    assert d.resolve("gemm", "gfx950", {}, [4, 2048, 1024]) is None
    assert d.resolve("gemm", "gfx942", {"semantics": {"precision": "fp8"}}, [4, 2048, 1024]) is math.sqrt


def test_dispatch_refuses_a_modified_artifact(tmp_path):
    d = gd.Dispatcher(manifest(tmp_path, body=KERNEL + "# edited\n"))
    with pytest.raises(gd.ManifestError, match="does not match"):
        d.resolve("gemm", "gfx942", {}, [4, 2048, 1024])


def test_dispatch_without_fallback_returns_none(tmp_path):
    d = gd.Dispatcher(manifest(tmp_path, fallback={"callable": None}))
    assert d.resolve("gemm", "gfx942", {}, [1, 2048, 1024]) is None


def test_dispatch_rejects_duplicate_keys(tmp_path):
    e = {"family_id": "gemm", "target": "gfx942", "contract": {}, "signature": [4, 2048, 1024], "artifact_id": "a1", "config_id": "x"}
    with pytest.raises(gd.ManifestError, match="duplicate"):
        gd.Dispatcher(manifest(tmp_path, entries=[e, dict(e, config_id="y")]))


def test_canon_matches_the_workflow_form():
    assert gd.canon({"b": 1, "a": [1, {"d": None, "c": "x"}]}) == '{"a":[1,{"c":"x","d":null}],"b":1}'
    assert gd.canon([4.0, True]) == "[4,true]"


def test_nested_import_requires_packaging_the_dependency(ws, tmp_path, capsys):
    src = ws / "kernel_src"
    src.mkdir()
    (src / "sibling_helper.py").write_text("def scale(x): return x * 2\n")
    (src / "gemm.py").write_text("from sibling_helper import scale\ndef gemm(x): return scale(x)\n")
    code, _, err = run(capsys, "export", "--workspace", str(ws), "--source-path", "kernel_src/gemm.py",
                       "--entrypoint", "gemm", "--out-dir", str(tmp_path / "artifact"))
    assert code == 2 and "workspace-local module 'sibling_helper'" in err


def test_reconstructs_candidate_against_its_recorded_commit(tmp_path, capsys):
    src = tmp_path / "lane"
    src.mkdir()

    def git(*argv):
        return subprocess.check_output(["git", "-c", "user.name=GEAK", "-c", "user.email=test@geak",
                                        "-c", "core.autocrlf=false", "-C", str(src), *argv])

    git("init", "-q")
    path = src / "gemm.py"
    def source(factor):
        return f"def gemm(x):\n    return x * {factor}\n".encode()

    path.write_bytes(source(1))
    git("add", ".")
    git("commit", "-qm", "root")
    path.write_bytes(source(2))
    git("commit", "-qam", "round one")
    base = git("rev-parse", "HEAD").decode().strip()
    path.write_bytes(source(3))
    patch = tmp_path / "case.diff"
    patch.write_bytes(git("diff"))
    path.write_bytes(source(4))
    git("commit", "-qam", "final lane winner")
    root = git("rev-list", "--max-parents=0", "HEAD").decode().strip()
    cumulative = tmp_path / "final.diff"
    cumulative.write_bytes(git("diff", f"{root}..HEAD"))
    for diff, ref, expected in [(patch, base, source(3)), (cumulative, root, source(4))]:
        code, out, err = run(capsys, "export", "--workspace", str(src), "--source-path", "gemm.py",
                             "--entrypoint", "gemm", "--out-dir", str(tmp_path / "art"), "--patch", str(diff),
                             "--base-commit", ref)
        assert code == 0, err
        assert Path(json.loads(out)["file"]).read_bytes() == expected
        assert json.loads(out)["base_commit"] == ref and path.read_bytes() == source(4)


def test_actual_oracle_and_timing_execution_must_match(ws, tmp_path, capsys):
    from textwrap import dedent
    artifact = tmp_path / "artifact.py"
    artifact.write_text(dedent("""\
        def _geak_strategy_0(x):
            return x + 1
        def _geak_strategy_default(x):
            return x + 2
        def gemm(x):
            return _geak_strategy_0(x) if x < 4 else _geak_strategy_default(x)
    """))
    (ws / "other_impl.py").write_text("def gemm(x): return x + 1\n")
    (ws / "harness.py").write_text(dedent("""\
        import sys
        import gemm
        import other_impl
        assert sys.getprofile() is None, "benchmark loops must run without a profiler"
        # Direct helper calls outside the public wrapper are never branch evidence.
        gemm._geak_strategy_default(1)
        gemm._geak_strategy_0(1)
        x = int(sys.argv[2])
        target = other_impl.gemm if sys.argv[1] == 'other' else gemm.gemm
        assert target(x) == (x+1 if x < 4 else x+2)
    """))
    receipt_path = tmp_path / "evidence.json"
    def measure(module, value):
        return run(capsys, "run-bound", "--workspace", str(ws), "--source-path", "gemm.py", "--file", str(artifact),
                   "--digest", ft.sha256(artifact), "--entrypoint", "gemm", "--receipt", str(receipt_path),
                   "--observe", "_geak_strategy_0", "--observe", "_geak_strategy_default",
                   "--", sys.executable, "harness.py", module, str(value))

    code, _, err = measure("candidate", 3)
    assert code == 0, err
    evidence = json.loads(receipt_path.read_text())
    assert evidence["executed_source_sha256"] == ft.sha256(artifact)
    assert evidence["observed"] == ["_geak_strategy_0"]
    assert evidence["observed_targets"] == ["_geak_strategy_0", "_geak_strategy_default"]
    code, _, err = measure("candidate", 4)
    assert code == 0, err
    assert json.loads(receipt_path.read_text())["observed"] == ["_geak_strategy_default"]
    # The candidate was imported and the stock oracle passed. Only invocation counts as evidence.
    code, _, err = measure("other", 3)
    assert code == 2 and "did not execute" in err and not receipt_path.exists()


def test_rejects_stale_module_with_unchanged_public_wrapper(ws, tmp_path, capsys):
    import marshal
    source = "def inner(x): return x * 2\ndef gemm(x): return inner(x)\n"
    artifact = tmp_path / "artifact.py"
    artifact.write_text(source)
    path = (ws / "gemm.py").resolve()
    (ws / "stale_code").write_bytes(marshal.dumps(compile(source.replace("* 2", "* 3"), str(path), "exec")))
    (ws / "harness.py").write_text("import marshal\nfrom pathlib import Path\nscope = {}\n"
                                   "exec(marshal.loads(Path('stale_code').read_bytes()), scope)\n"
                                   "assert scope['gemm'](2) == 6\n")
    code, _, err = run(capsys, "run-bound", "--workspace", str(ws), "--source-path", "gemm.py",
                       "--file", str(artifact), "--digest", ft.sha256(artifact), "--entrypoint", "gemm",
                       "--receipt", str(tmp_path / "receipt.json"), "--", sys.executable, "harness.py")
    assert code == 2 and "did not execute" in err


def test_candidate_must_execute_inside_the_timed_leg(ws, tmp_path, capsys):
    artifact = tmp_path / "candidate.py"
    artifact.write_text(KERNEL)
    (ws / "combined.py").write_text("from gemm import gemm\nimport sys\n"
                                    "def correctness(): return gemm(2)\n"
                                    "def timing(): return gemm(2) if sys.argv[1] == 'candidate' else 4\n"
                                    "assert correctness() == timing() == 4\n")
    receipt = tmp_path / "timing.json"
    args = ["run-bound", "--workspace", str(ws), "--source-path", "gemm.py", "--entrypoint", "gemm",
            "--file", str(artifact), "--digest", ft.sha256(artifact), "--scope", "combined.py:timing",
            "--receipt", str(receipt), "--", sys.executable, "combined.py"]
    code, _, err = run(capsys, *args, "stock")
    assert code == 2 and "did not execute" in err and not receipt.exists()
    code, _, err = run(capsys, *args, "candidate")
    assert code == 0, err
    assert json.loads(receipt.read_text())["callsite"] == "combined.py:timing"


def test_general_and_repeated_receipts_require_the_artifact_and_timed_callsite(tmp_path):
    artifact = {"entrypoint": "gemm", "source_digest": sha(KERNEL.encode())}
    correct = {"entrypoint": "gemm", "executed_source_sha256": artifact["source_digest"]}
    (tmp_path / "correctness.json").write_text(json.dumps(correct))
    ft.read_execution_receipts(tmp_path, artifact, 0)
    with pytest.raises(ValueError, match="timing_1.json"):
        ft.read_execution_receipts(tmp_path, artifact, 1)
    timed = {**correct, "callsite": "runner.py:bench:12"}
    (tmp_path / "timing_1.json").write_text(json.dumps(timed))
    (tmp_path / "timing_2.json").write_text(json.dumps(correct))
    with pytest.raises(ValueError, match="callsite"):
        ft.read_execution_receipts(tmp_path, artifact, 2)
    (tmp_path / "timing_2.json").write_text(json.dumps(timed))
    ft.read_execution_receipts(tmp_path, artifact, 2)
    for change in ({"entrypoint": "other"}, {"source_digest": "1" * 64}):
        with pytest.raises(ValueError, match="does not match"):
            ft.read_execution_receipts(tmp_path, {**artifact, **change}, 2)


def test_missing_or_malformed_general_receipt_fails(tmp_path):
    artifact = {"entrypoint": "row_sum", "source_digest": "2" * 64}
    with pytest.raises(ValueError, match="correctness.json"):
        ft.read_execution_receipts(tmp_path, artifact, 0)
    (tmp_path / "correctness.json").write_text("partial JSON{")
    with pytest.raises(ValueError, match="cannot read execution receipt"):
        ft.read_execution_receipts(tmp_path, artifact, 0)


def test_branch_receipts_check_guard_order_and_actual_default(tmp_path):
    artifact = {"entrypoint": "run", "source_digest": "a" * 64}
    cand = {"artifact": artifact, "guards": [{"strategy": "a"}, {"strategy": "b"}], "default_strategy": "b"}
    cases = [{"branch": "a"}, {"branch": "b"}]
    checks = [{"kind": "boundary", "guard_index": 0, "matched": True, "branch": "a"},
              {"kind": "boundary", "guard_index": 0, "matched": False, "branch": "b"},
              {"kind": "boundary", "guard_index": 1, "matched": True, "branch": "b"},
              {"kind": "boundary", "guard_index": 1, "matched": False, "branch": "b"},
              {"kind": "fallback", "branch": "b"}]
    directory = tmp_path / "branches"
    directory.mkdir()
    first, second, default = "_geak_strategy_0", "_geak_strategy_1", "_geak_strategy_default"

    def write(label, observed, **fields):
        receipt = {"entrypoint": "run", "executed_source_sha256": "a" * 64,
                   "probe_id": label, "observed_targets": [first, second, default], "observed": observed, **fields}
        (directory / f"{label}.json").write_text(json.dumps(receipt))

    for label, observations in (("case", [first, second]), ("check", [first, second, second, default, default])):
        for index, name in enumerate(observations):
            write(f"{label}_{index}", [name])
    ft.read_branch_receipts(tmp_path, cand, cases, checks)
    for observed, overrides, why in [
            ([second], {}, "wrong guard side or fallback"), ([], {}, "exactly one"), ([first, default], {}, "exactly one"),
            ([default], {"observed_targets": [default]}, "every private strategy"),
            ([default], {"probe_id": "case_1"}, "different case or guard probe"),
            ([default], {"executed_source_sha256": "b" * 64}, "digest and entrypoint"),
            ([default], {"entrypoint": "other"}, "digest and entrypoint")]:
        write("check_4", observed, **overrides)
        with pytest.raises(ValueError, match=why):
            ft.read_branch_receipts(tmp_path, cand, cases, checks)
    write("check_4", [default])
    write("check_3", [second])
    with pytest.raises(ValueError, match="wrong guard side or fallback"):
        ft.read_branch_receipts(tmp_path, cand, cases, checks)
    (directory / "case_1.json").unlink()
    with pytest.raises(ValueError, match="case_1.json"):
        ft.read_branch_receipts(tmp_path, cand, cases, checks)


def test_relocated_protocol_keeps_identity_but_edit_invalidates_it(tmp_path, capsys):
    def measured(name, runner):
        local = tmp_path / name / "workspace"
        local.mkdir(parents=True, exist_ok=True)
        (local / "bench.py").write_text(runner)
        manifest = local.parent / "COMMANDMENT.md"
        manifest.write_text(f"FULL_BENCHMARK: cd {local} && python bench.py\n")
        code, out, err = run(capsys, "identity", "--workspace", str(local), "--commandment", str(manifest),
                             "--harness-file", "bench.py", "--gpu-id", "cpu")
        assert code == 0, err
        return json.loads(out)
    one = measured("run-one", "print(1)")
    two = measured("run-two", "print(1)")
    assert one == two and one["runtime"]["python"] and one["hardware"]["device"] == "cpu"
    assert measured("run-two", "print(2)")["harness_digest"] != one["harness_digest"]


def test_resolver_matches_full_abi_and_fallback_scope(tmp_path):
    p = manifest(tmp_path, fallback={"callable": "math:sqrt", "contract": {"semantics": {"dtype": "bf16"}},
                                     "family_id": "gemm", "targets": ["gfx942"]})
    m = json.loads(p.read_text())
    m["entries"][0]["contract"] = {"dtype": "fp8", "op_kind": "gemm"}
    p.write_text(json.dumps(m))
    d = gd.Dispatcher(p)
    sig = [4, 2048, 1024]
    assert d.resolve("gemm", "gfx942", {"dtype": "fp8", "op_kind": "gemm"}, sig)(2) == 4
    assert d.resolve("gemm", "gfx942", {"dtype": "bf16", "op_kind": "gemm"}, sig) is None
    assert d.resolve("gemm", "gfx942", {"semantics": {"dtype": "bf16", "layout": "strided"}}, sig)(4) == 2
    assert d.resolve("gemm", "gfx950", {"semantics": {"dtype": "bf16"}}, sig) is None
    assert d.resolve("other", "gfx942", {"semantics": {"dtype": "bf16"}}, sig) is None


def test_independent_reduction_package_replay_and_dispatch(tmp_path, capsys):
    task = tmp_path / "reduce_task"
    task.mkdir()
    (task / "row_sum.py").write_text("def row_sum(values):\n    return [sum(row) for row in values]\n")
    axes = ["rows", "reduce_extent"]
    contract = {"op_kind": "reduction", "semantics": {"operation": "sum", "axis": -1}}
    revision = tmp_path / "reduce_revision"
    code, out, err = run(capsys, "export", "--workspace", str(task), "--source-path", "row_sum.py",
                         "--entrypoint", "row_sum", "--out-dir", str(revision / "artifacts"), "--adapter",
                         "python_reduction", "--signature-axes", json.dumps(axes))
    assert code == 0, err
    artifact = json.loads(out)
    assert artifact["signature_axes"] == axes and artifact["adapter"] == "python_reduction"
    entries = []
    for rows, extent in [(2, 3), (4, 5)]:
        sibling = tmp_path / f"sibling_{rows}_{extent}"
        sibling.mkdir()
        # Another task can call the same ABI from a different workspace source path.
        (sibling / "impl.py").write_text("def row_sum(values): return []\n")
        (sibling / "check.py").write_text("from impl import row_sum\n"
                                          f"assert row_sum([[1] * {extent}] * {rows}) == [{extent}] * {rows}\n")
        receipt = sibling / "receipt.json"
        code, _, err = run(capsys, "run-bound", "--file", artifact["file"], "--digest", artifact["source_digest"],
                           "--entrypoint", "row_sum", "--source-path", "impl.py", "--workspace", str(sibling),
                           "--receipt", str(receipt), "--", sys.executable, "check.py")
        assert code == 0, err
        entries.append({"family_id": "row_sum", "target": "cpu", "contract": contract, "signature": [rows, extent],
                        "artifact_id": "sum", "evidence": json.loads(receipt.read_text())})
    path = revision / "dispatch_manifest.json"
    path.write_text(json.dumps({"workload_id": "row_sum", "revision": 1, "entries": entries,
                                "families": [{"family_id": "row_sum", "signature_axes": axes}],
                                "artifacts": [{**artifact, "artifact_id": "sum", "path": "artifacts/row_sum.py"}]}))
    dispatcher = gd.Dispatcher(path)
    for rows, extent in [(2, 3), (4, 5)]:
        fn = dispatcher.resolve("row_sum", "cpu", contract, (rows, extent))
        assert fn([list(range(extent))] * rows) == [sum(range(extent))] * rows
    assert dispatcher.resolve("row_sum", "cpu", contract, (2, 5)) is None
