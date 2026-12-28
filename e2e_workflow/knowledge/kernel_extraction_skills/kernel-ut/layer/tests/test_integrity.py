"""judge/integrity.py (judge_specs §7): OLD sha helpers + verify_integrity, new tree_sha / pin / snapshot."""
import importlib.util
import json
import os
import stat
import sys

import pytest

JUDGE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "judge")


@pytest.fixture()
def ig():
    spec = importlib.util.spec_from_file_location("_t_integrity", os.path.join(JUDGE, "integrity.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _w(path, text, mode=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)
    if mode is not None:
        os.chmod(path, mode)


def _tree(root, order):
    files = {"a.py": "A", "sub/b.json": "{}", "sub/deep/c.txt": "C"}
    for rel in order:
        _w(os.path.join(root, rel), files[rel])
    return root


def test_tree_sha_stable_order(tmp_path, ig):
    a = _tree(str(tmp_path / "a"), ["a.py", "sub/b.json", "sub/deep/c.txt"])
    b = _tree(str(tmp_path / "b"), ["sub/deep/c.txt", "a.py", "sub/b.json"])
    assert ig.tree_sha(a) == ig.tree_sha(b)
    base = ig.tree_sha(a)
    _w(os.path.join(b, "sub", "b.json"), "{ }")
    assert ig.tree_sha(b) != base                                    # content
    os.rename(os.path.join(a, "a.py"), os.path.join(a, "a2.py"))
    assert ig.tree_sha(a) != base                                    # name
    os.rename(os.path.join(a, "a2.py"), os.path.join(a, "a.py"))
    assert ig.tree_sha(a) == base
    os.chmod(os.path.join(a, "a.py"), 0o755)
    assert ig.tree_sha(a) != base                                    # exec bit (git mode 100755)
    os.chmod(os.path.join(a, "a.py"), 0o444)
    assert ig.tree_sha(a) == base                                    # a-w is not a mode change (100644)
    os.chmod(os.path.join(a, "a.py"), 0o644)
    os.makedirs(os.path.join(a, "empty"))
    assert ig.tree_sha(a) == base                                    # empty dirs carry no line
    _w(os.path.join(a, "__pycache__", "x.pyc"), "junk")
    assert ig.tree_sha(a) != base
    assert ig.tree_sha(a, exclude=("__pycache__",)) == base
    with pytest.raises(FileNotFoundError):
        ig.tree_sha(str(tmp_path / "nope"))


def test_symlink_as_link(tmp_path, ig):
    root = str(tmp_path / "t")
    _w(os.path.join(root, "target.txt"), "one")
    os.symlink("target.txt", os.path.join(root, "link"))
    s0 = ig.tree_sha(root)
    _w(str(tmp_path / "outside.txt"), "x")
    os.symlink(str(tmp_path / "outside.txt"), os.path.join(root, "out"))
    s1 = ig.tree_sha(root)
    assert s1 != s0
    _w(str(tmp_path / "outside.txt"), "changed")                     # never followed: only the link text counts
    assert ig.tree_sha(root) == s1
    os.remove(os.path.join(root, "link"))
    os.symlink("target.txt ", os.path.join(root, "link"))           # another link text
    assert ig.tree_sha(root) != s1
    os.makedirs(str(tmp_path / "d"))
    _w(str(tmp_path / "d" / "big.bin"), "B" * 100)
    os.symlink(str(tmp_path / "d"), os.path.join(root, "dirlink"))  # a link to a dir: one entry, not descended
    s2 = ig.tree_sha(root)
    _w(str(tmp_path / "d" / "big.bin"), "C" * 100)
    assert ig.tree_sha(root) == s2


def test_snapshot_readonly(tmp_path, ig):
    task = str(tmp_path / "task")
    _w(os.path.join(task, "layer_hooks.py"), "H = 1\n")
    _w(os.path.join(task, "mk_ut", "rank_exec.py"), "R = 1\n")
    _w(os.path.join(task, "hooks", "sub", "m.py"), "M = 1\n")
    _w(os.path.join(task, "kernel_src", "mk_adapter.py"), "K = 1\n")
    os.symlink("m.py", os.path.join(task, "hooks", "sub", "alias.py"))
    dest = str(tmp_path / "snap")
    done = ig.snapshot(task, dest, ["layer_hooks.py", "mk_ut", "hooks", "kernel_src"])
    assert done == sorted(["layer_hooks.py", "mk_ut/rank_exec.py", "hooks/sub/m.py", "hooks/sub/alias.py",
                           "kernel_src/mk_adapter.py"])
    for rel in done:
        p = os.path.join(dest, rel)
        if os.path.islink(p):
            assert os.readlink(p) == "m.py"
            continue
        assert not os.stat(p).st_mode & 0o222, rel                   # a-w
        assert os.access(p, os.R_OK), rel
        with open(p) as fa, open(os.path.join(task, rel)) as fb:
            assert fa.read() == fb.read()
    # pinned files are hard links (same inode, same device); kernel_src is a copy: the live workspace stays writable
    assert os.stat(os.path.join(dest, "layer_hooks.py")).st_ino == os.stat(os.path.join(task, "layer_hooks.py")).st_ino
    assert os.stat(os.path.join(dest, "kernel_src", "mk_adapter.py")).st_ino != \
        os.stat(os.path.join(task, "kernel_src", "mk_adapter.py")).st_ino
    assert os.stat(os.path.join(task, "kernel_src", "mk_adapter.py")).st_mode & stat.S_IWUSR
    assert ig.tree_sha(os.path.join(dest, "hooks")) == ig.tree_sha(os.path.join(task, "hooks"))
    with pytest.raises(FileExistsError):
        ig.snapshot(task, dest, ["layer_hooks.py"])
    with pytest.raises(ValueError):
        ig.snapshot(task, str(tmp_path / "snap2"), ["../outside"])
    with pytest.raises(FileNotFoundError):
        ig.snapshot(task, str(tmp_path / "snap3"), ["cases.json"])


def test_verify_integrity_missing(tmp_path, ig):
    task = str(tmp_path / "task")
    _w(os.path.join(task, "layer_hooks.py"), "H = 1\n")
    _w(os.path.join(task, "cases.json"), "{}")
    _w(os.path.join(task, "mk_ut", "compare.py"), "C = 1\n")
    _w(os.path.join(task, "meta.json"), "{}")
    integ = ig.pin(task, ["layer_hooks.py", "cases.json", "mk_ut"])
    with open(os.path.join(task, "meta.json")) as fh:
        meta = json.load(fh)
    assert meta["integrity"] == integ and set(integ) == {"layer_hooks.py", "cases.json", "mk_ut"}
    assert integ["mk_ut"] == ig.sha256_tree(os.path.join(task, "mk_ut"))             # OLD tree hash for dirs
    assert integ["cases.json"] == ig.sha256_file(os.path.join(task, "cases.json"))
    assert ig.verify_integrity(task, meta) == []
    _w(os.path.join(task, "mk_ut", "__pycache__", "compare.cpython-312.pyc"), "x")    # OLD: bytecode not hashed
    assert ig.verify_integrity(task, meta) == []
    os.remove(os.path.join(task, "cases.json"))
    _w(os.path.join(task, "mk_ut", "compare.py"), "C = 2\n")
    bad = ig.verify_integrity(task, meta)
    assert bad[0] == "cases.json: missing" and bad[1].startswith("mk_ut: sha256 ") and len(bad) == 2
    with pytest.raises(ValueError, match="kernel_src"):
        ig.pin(task, ["kernel_src/x.py"])
    with pytest.raises(ValueError):
        ig.pin(task, ["/etc/passwd"])
    with pytest.raises(ValueError):
        ig.pin(task, ["../x"])
    with pytest.raises(FileNotFoundError):
        ig.pin(task, ["cases.json"])
