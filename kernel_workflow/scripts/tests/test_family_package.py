"""Exercise real package bytes, isolated imports, execution probes and workload snapshots on CPU."""
import json
import sqlite3
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_family_registry import scenario, simulate

import family_package as package
import family_search as fs
import family_tools as tools
from geak_dispatch import Dispatcher, ManifestError


@pytest.fixture
def workspace(tmp_path):
    ws = tmp_path / "lane"
    src = ws / "kernel_src"
    (src / "ops").mkdir(parents=True)
    (src / "__init__.py").write_text("VERSION = 1\n")
    (src / "ops/__init__.py").write_text("")
    (src / "ops/scale.py").write_text("def scale(x): return 2 * x\n")
    (src / "constants.py").write_text("OFFSET = 1\n")
    (src / "entry.py").write_text(
        "from .ops.scale import scale\n"
        "from kernel_src import VERSION\n"
        "def gemm(x):\n"
        "    from constants import OFFSET\n"
        "    return scale(x) + OFFSET * VERSION\n")
    (ws / "unittest.py").write_text("# frozen\n")
    return ws


def export(ws, out, *extra):
    from argparse import Namespace
    args = Namespace(workspace=ws, source_path="kernel_src/entry.py", entrypoint="gemm", out_dir=out,
                     adapter="kernel_package", build_identity="", signature_axes='["M"]')
    if extra:
        args.patch, args.base_commit = extra
    return tools.export(args)


def load(artifact):
    return package.load_archive(Path(artifact["file"]).read_bytes(), "gemm")


def test_historical_patch_includes_unchanged_helpers_and_rejects_oracle_changes(workspace, tmp_path):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(workspace), "-c", "user.name=test",
                                        "-c", "user.email=test@geak", "-c", "core.autocrlf=false", *args])
    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "seed")
    base = git("rev-parse", "HEAD").decode().strip()
    src = workspace / "kernel_src"
    (src / "constants.py").write_bytes(b"OFFSET = 4\n")
    (src / "ops/scale.py").write_bytes(b"def scale(x): return 3*x\n")
    patch = tmp_path / "case.diff"
    patch.write_bytes(git("diff", "--binary"))
    (workspace / "unittest.py").write_text("raise AssertionError\n")
    bad = tmp_path / "bad.diff"
    bad.write_bytes(git("diff", "--binary"))
    git("commit", "-qam", "other candidate")
    (src / "constants.py").write_text("OFFSET = 100\n")
    (src / "entry.py").write_text("raise AssertionError\n")
    a = export(workspace, tmp_path / "a", patch, base)
    b = export(workspace, tmp_path / "b", patch, base)
    assert a["source_digest"] == b["source_digest"] and load(a)(5) == 19
    assert (src / "entry.py").read_text() == "raise AssertionError\n"
    with pytest.raises(ValueError, match="only the editable"):
        export(workspace, tmp_path / "bad", bad, base)


def test_lazy_imports_are_isolated_and_helpers_affect_identity(workspace, tmp_path):
    first = export(workspace, tmp_path / "one")
    (workspace / "kernel_src/constants.py").write_text("OFFSET = 10\n")
    second = export(workspace, tmp_path / "two")
    assert first["source_digest"] != second["source_digest"]
    a, b = load(first), load(second)
    assert (b(3), a(3), b(3)) == (16, 7, 16)
    with pytest.raises(ValueError, match="metadata"):
        package.unpack(Path(first["file"]).read_bytes(), "other")


def test_package_without_init_can_use_private_helpers_and_data(workspace, tmp_path):
    src = workspace / "kernel_src"
    (src / "__init__.py").unlink()
    (src / "ops/__init__.py").unlink()
    (src / "offset.txt").write_text("3")
    (src / "entry.py").write_text("from pathlib import Path\nfrom ops.scale import scale\n"
                                  "def gemm(x): return scale(x) + int(Path(__file__).with_name('offset.txt').read_text())\n")
    art = export(workspace, tmp_path / "a")
    (src / "offset.txt").write_text("13")
    assert load(art)(3) == 9


def test_missing_dependency_fails_isolated_export(workspace, tmp_path):
    (workspace / "outside_helper.py").write_text("FACTOR = 1\n")
    (workspace / "kernel_src/entry.py").write_text("import outside_helper\ndef gemm(x): return x * outside_helper.FACTOR\n")
    with pytest.raises(ValueError, match="isolated import"):
        export(workspace, tmp_path / "art")


def test_replay_binds_real_entry_in_sibling_and_checks_whole_tree(workspace, tmp_path):
    artifact = export(workspace, tmp_path / "art")
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    (sibling / "impl.py").write_text("def gemm(x): return -1\n")
    (sibling / "constants.py").write_text("OFFSET = -1\n")
    (sibling / "test.py").write_text(
        "from impl import gemm\nimport sys, inspect\nfrom pathlib import Path\n"
        "def measure(): return gemm(5) if sys.argv[1] != 'stock' else 11\n"
        "assert gemm(5) == measure() == 11\n"
        "if sys.argv[1]=='mutate': Path(inspect.getfile(gemm)).with_name('constants.py').write_text('OFFSET=0')\n")
    receipt = tmp_path / "timing_1.json"
    args = ["run-bound", "--file", artifact["file"], "--digest", artifact["source_digest"],
            "--entrypoint", "gemm", "--source-path", "impl.py", "--workspace", str(sibling),
            "--receipt", str(receipt), "--scope", "test.py:measure", "--", sys.executable, "test.py"]
    for _ in range(3):
        assert tools.main([*args, "candidate"]) == 0
        assert tools.read_artifact_receipt(receipt, artifact)["callsite"] == "test.py:measure"
    assert (sibling / "constants.py").read_text() == "OFFSET = -1\n"
    for mode in ("stock", "mutate"):
        assert tools.main([*args, mode]) == 2
        assert not receipt.exists()


@pytest.mark.parametrize("name", ["src/../harness.py", "src//abs.py", "src/C:/bad.py", "src/lib.so", "src/ENTRY.py"])
def test_refuse_invalid_members(name, workspace, tmp_path):
    artifact = export(workspace, tmp_path / "art")
    with zipfile.ZipFile(artifact["file"], "a") as archive:
        archive.writestr(name, b"")
    with pytest.raises(ValueError):
        load(artifact)


@pytest.mark.parametrize("language", ["flydsl", "hip", "ck", "asm", "opus", "gluon", "triton", "future_dsl"])
def test_backend_independent_scheduling(language, tmp_path):
    st = scenario(tmp_path, "first", "A", [16, 48, 512], defaults={"mode": "author", "target_language": language})
    st["results"]["plan:plan"] = None
    jobs = fs.step(st)["actions"]
    assert sorted(j["role"] for j in jobs) == ["freeze", "freeze", "representative"]
    assert all(j["args"]["target_language"] == language for j in jobs)
    rep = next(j for j in jobs if j["role"] == "representative")
    assert len(rep["args"]["family_siblings"]) == 2


def test_package_cold_warm_dispatch_and_snapshot_integrity(workspace, tmp_path):
    def exporter(inputs):
        assert inputs["ADAPTER"] == "kernel_package"
        return export(workspace, Path(inputs["ARTIFACT_DIR"]))

    def state(name, language="flydsl"):
        return scenario(tmp_path, name, name, [16, 48, 512], defaults={"target_language": language, "mode": "author"})

    cold, jobs = simulate(state("cold"), exporter=exporter)
    assert [k for k, _ in jobs].count("export") == 1
    assert cold["summary"]["lanes_started"] == 1 and cold["summary"]["replay_jobs"] == 3
    warm, _ = simulate(state("warm"), exporter=exporter)
    assert warm["summary"]["registry_hits"] == 3 and warm["summary"]["lanes_started"] == 0
    other, _ = simulate(state("other", "future_dsl"), exporter=exporter)
    assert other["summary"]["registry_hits"] == 0
    for result in (cold, warm):
        resolver = Dispatcher(result["active_manifest_path"])
        assert len(resolver.index) == 3 and len(resolver.artifacts) == 1
        entry = next(iter(resolver.index.values()))
        calls = {m: resolver.resolve(entry["family_id"], entry["target"], entry["contract"], [m])
                 for m in (16, 32, 48, 512)}
        assert calls[16] is calls[48] is calls[512]
        assert calls[32] is None and calls[48](5) == 11
        art = next(iter(resolver.artifacts.values()))
        assert art["adapter"] == "kernel_package" and art["path"].endswith(".zip")
    path = resolver.artifact_file(art)
    path.write_bytes(path.read_bytes() + b"corrupted")
    with pytest.raises(ManifestError, match="sha256"):
        Dispatcher(warm["active_manifest_path"]).load(art["artifact_id"])
    registry = tmp_path / "registry" / "packages" / art["source_digest"] / "kernel.zip"
    registry.write_bytes(b"invalid")
    recovered, _ = simulate(state("fresh"), exporter=exporter)
    assert recovered["summary"]["lanes_started"] == 1
    assert json.loads(Path(recovered["results_path"]).read_text())["import_errors"]


def test_old_single_file_registry_is_still_discoverable(tmp_path):
    cold = scenario(tmp_path, "old", "A", [16])
    simulate(cold)
    ctx, errors = fs.validate(cold)
    assert not errors
    family = fs.Family(cold, ctx)
    compatibility = family.compatibility(family.parts[0])
    legacy_key = fs.digest({**compatibility, "adapter": "python_single_file"})
    db = sqlite3.connect(tmp_path / "registry" / "registry.sqlite3")
    try:
        with db:
            db.execute("UPDATE observations SET compatibility=?", (legacy_key,))
    finally:
        db.close()
    warm, _ = simulate(scenario(tmp_path, "new", "B", [16]))
    assert warm["summary"]["registry_hits"] == 1 and warm["summary"]["lanes_started"] == 0
