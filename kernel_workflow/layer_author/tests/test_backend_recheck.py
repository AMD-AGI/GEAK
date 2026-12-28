"""backend_table.py recheck (WP-D2a): a backend table is a cache of facts read at one framework commit; against a
source checkout of another version it is reported ``needs_rederive``, never trusted silently. CPU only: a fake
framework checkout (a git repo) in tmp_path."""
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys

import pytest

LA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(LA, "skills", "layer-contract", "tools", "backend_table.py")
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _bt():
    spec = importlib.util.spec_from_file_location("_bt_recheck", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c",
                           "commit.gpgsign=false"] + list(args), check=True, capture_output=True,
                          text=True).stdout.strip()


BODY = ["def helper():", "    return 1", "", "def scale(x):", "    s = x / 448.0", "    return s", ""]


@pytest.fixture()
def repo(tmp_path):
    """A fake vLLM checkout: commit A holds vllm/ops/quant.py; commit B inserts 3 lines at the top (scale moves
    down by 3) and rewrites helper (its cited lines change)."""
    r = tmp_path / "vllm"
    (r / "vllm" / "ops").mkdir(parents=True)
    (r / "vllm" / "ops" / "quant.py").write_text("\n".join(BODY))
    (r / "vllm" / "ops" / "same.py").write_text("X = 1\nY = 2\n")
    _git(r, "init", "-q")
    _git(r, "add", "-A")
    _git(r, "commit", "-q", "-m", "A")
    a = _git(r, "rev-parse", "HEAD")
    new = ["# header", "# header", "# header", "def helper():", "    return 2"] + BODY[2:]
    (r / "vllm" / "ops" / "quant.py").write_text("\n".join(new))
    _git(r, "commit", "-q", "-am", "B")
    return r, a, _git(r, "rev-parse", "HEAD")


def _table(commit, refs, symbol="scale"):
    return {"schema": 1, "framework": "vllm", "backend": "FAKE", "source": {"repo": "vllm", "commit": commit[:10]},
            "ops": {"op": {"native_sources": [{"file": "vllm/ops/quant.py", "symbol": symbol}],
                           "facts": [{"id": f"f{i}", "claim": "c", "status": "source_read", "checked": "read",
                                      "source": [ref]} for i, ref in enumerate(refs)]}}}


def test_matching_checkout_is_current(repo):
    B = _bt()
    r, a, _b = repo
    _git(r, "checkout", "-q", a)
    rep = B.recheck_table(_table(a, ["vllm/ops/quant.py:4-6", "vllm/ops/quant.py:1-2"]), str(r),
                          B.checkout_commit(str(r), "vllm")[0])
    assert rep["verdict"] == "current", rep
    assert rep["version"]["verdict"] == "aligned" and rep["citations"]["ok"] == 2 and not rep["symbols_missing"]


def test_moved_and_changed_citations_reported(repo):
    B = _bt()
    r, a, b = repo
    rep = B.recheck_table(_table(a, ["vllm/ops/quant.py:4-6", "vllm/ops/quant.py:1-2", "vllm/ops/gone.py:1-2",
                                     "vllm/ops/quant.py:90-99"]), str(r), b)
    c = rep["citations"]
    assert rep["verdict"] == "needs_rederive"
    assert rep["version"]["verdict"] == "mismatch"
    assert [x["now"] for x in c["moved"]] == ["vllm/ops/quant.py:7-9"]          # scale() moved down by 3
    assert [x["ref"] for x in c["changed"]] == ["vllm/ops/quant.py:1-2"]       # helper() rewritten
    assert sorted(x["ref"] for x in c["stale"]) == ["vllm/ops/gone.py:1-2", "vllm/ops/quant.py:90-99"]
    assert any("mismatch" in why for why in rep["reasons"])


def test_other_version_with_identical_lines_still_needs_rederive(repo):
    """Same cited text, other commit: never trusted silently (the table records the commit it was read at)."""
    B = _bt()
    r, a, b = repo
    rep = B.recheck_table(_table(a, ["vllm/ops/same.py:1-2"]), str(r), b)      # a file B did not touch
    assert rep["citations"]["ok"] == 1 and not rep["citations"]["moved"]
    assert rep["verdict"] == "needs_rederive" and rep["version"]["verdict"] == "mismatch"


def test_old_text_unavailable_is_unverifiable_not_ok(repo, tmp_path):
    """A plain copy (no git) of another version and no --old-src: ranges are checked, the text cannot be."""
    B = _bt()
    r, a, b = repo
    plain = tmp_path / "plain"
    shutil.copytree(r / "vllm", plain / "vllm")
    commit, how = B.checkout_commit(str(plain), "vllm")
    assert commit == "" and "unknown" in how
    rep = B.recheck_table(_table(a, ["vllm/ops/quant.py:4-6"]), str(plain), commit)
    assert rep["citations"]["unverifiable"] == 1 and rep["verdict"] == "needs_rederive"
    assert rep["version"]["verdict"] == "unknown"
    # with a checkout of the table's commit as --old-src the move is found again
    _git(r, "checkout", "-q", a)
    rep = B.recheck_table(_table(a, ["vllm/ops/quant.py:4-6"]), str(plain), b, old_src=str(r))
    assert [x["now"] for x in rep["citations"]["moved"]] == ["vllm/ops/quant.py:7-9"]


def test_version_file_hash_and_symbol_warning(repo, tmp_path):
    B = _bt()
    r, a, _b = repo
    plain = tmp_path / "plain"
    shutil.copytree(r / "vllm", plain / "vllm")
    (plain / "vllm" / "_version.py").write_text(f"__version__ = version = '0.1.0.dev1+g{a[:9]}.rocm1'\n")
    commit, how = B.checkout_commit(str(plain), "vllm")
    assert commit == a[:9] and "build hash" in how
    rep = B.recheck_table(_table(a, [], symbol="Cls.scale / no_such_fn (annotation)"), str(plain), commit)
    assert rep["version"]["verdict"] == "aligned"
    assert rep["symbols_missing"] == [{"op": "op", "file": "vllm/ops/quant.py", "symbols": ["no_such_fn"]}]
    assert rep["verdict"] == "current"            # a symbol text miss is a warning, not version drift


def _tables_digest(B):
    h = hashlib.sha256()
    for fw, be in B._all_tables():
        with open(B.path(fw, be), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


def test_cli_recheck_real_tables_against_fake_checkout_is_read_only(repo):
    """Every real vLLM table against a checkout of another version: all needs_rederive, exit 1, tables untouched."""
    B = _bt()
    r, _a, b = repo
    before = _tables_digest(B)
    p = subprocess.run([sys.executable, "-B", TOOL, "recheck", "--framework", "vllm", "--src", str(r), "--json"],
                       env=ENV, capture_output=True, text=True, timeout=600)
    assert p.returncode == 1, p.stderr[-1500:]
    rep = json.loads(p.stdout)
    n = sum(1 for fw, _ in B._all_tables() if fw == "vllm")
    assert rep["src_commit"] == b and len(rep["tables"]) == n
    assert rep["summary"] == {"current": 0, "needs_rederive": n}
    assert all(t["version"]["verdict"] == "mismatch" for t in rep["tables"])
    assert _tables_digest(B) == before


def test_cli_recheck_without_checkout_exits_2(tmp_path):
    p = subprocess.run([sys.executable, "-B", TOOL, "recheck", "--framework", "sglang", "--src",
                        str(tmp_path / "none")], env=ENV, capture_output=True, text=True, timeout=120)
    assert p.returncode == 2 and "no sglang source checkout" in p.stderr


def test_every_table_records_the_commit_it_was_read_at():
    """The version a table was derived for is its ``source.commit`` (recheck compares it); none may lack it."""
    B = _bt()
    for fw, be in B._all_tables():
        src = B.load(be, fw).get("source") or {}
        assert src.get("repo") == fw and B._is_commit(src.get("commit")), (fw, be, src)
