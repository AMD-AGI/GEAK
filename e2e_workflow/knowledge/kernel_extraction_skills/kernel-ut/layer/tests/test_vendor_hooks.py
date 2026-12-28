"""tools/vendor_hooks.py.

* ``--proven``: the materialised <task>/hooks/ is byte-identical (same file set, same sha256 per file) to what
  ``cp -r layer/examples/<fw>/hooks <task>/hooks`` produced at ac592ea6 (fixture = sha table of the ac592ea6 blobs):
  every frozen task's vendored package stays reproducible.
* the tree (default): MKSLIM2 WP-D1 retired the variant harnesses (``RETIRED``) from layer/examples. The explicit
  statement of what changed: the tree package is the fixture's file set minus exactly ``RETIRED[fw]``, and every file
  it still writes has the fixture's sha256, except ``MK_FIELDS_EDITED``: MKSLIM3-T1 declared ``mk_fields`` on the KV
  handle classes, pure insertions into the proven bytes (``test_mk_fields_edits_are_insertions``).
* ``MKFIX7_EDITED``: MKFIX7's edits, PORT(MKFIX7)-marked insertions plus explicitly enumerated hunks
  (``test_mkfix7_edits_are_insertions``).
* ``--proven`` (CLI) also writes ``hooks/mk_fields.json``, the proven classes' declaration (``proven_mk_fields.json``).
"""
import difflib
import hashlib
import json
import os
import re
import subprocess

import pytest

import example_hooks

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(LAYER, "examples")
FIXTURE = os.path.join(LAYER, "tests", "fixtures", "vendored_hooks_ac592ea6.json")
TOOL = os.path.join(LAYER, "tools", "vendor_hooks.py")
# MKSLIM3-T1: KV handle classes that declare mk_fields (cases_vllm.py is shared by both packages; cases_sglang_r1.py
# knows the new bytes of the two SGLang files)
MK_FIELDS_EDITED = {"vllm": ("cases_vllm.py",),
                    "sglang": ("cases_sglang.py", "cases_sglang_mt.py", "cases_sglang_r1.py", "cases_vllm.py")}
# MKCA4-T16: facts/moe_topk.json (cases_vllm counts the sorted-top-k flag's reads, prefix_live watches the target
# layer, facts_writer writes the fact): PORT (MKCA4-T16)-marked pure insertions (test_ca4_t16_edits_are_insertions)
CA4_T16_EDITED = {"vllm": ("cases_vllm.py", "facts_writer.py", "prefix_live.py"),
                  "sglang": ("cases_vllm.py", "facts_writer.py", "prefix_live.py")}
# MKDRAFT-3: new example files in the tree package (no proven / OLD original; tests/test_examples.py NEW_HOOK_RE)
ADDED = {"vllm": (), "sglang": ("fw_sglang_draft.py",)}
# MKFIX7: "<package>/<file>" -> {"why": reason, "hunks": allowed non-insertion hunks}. The tree bytes = the proven
# bytes plus inserted blocks, each PORT(MKFIX7)-marked (or carrying the mark of another table that lists the file),
# plus exactly the listed hunks, each ``(tag, old text, new text)`` of a difflib opcode, verbatim
# (test_mkfix7_edits_are_insertions).
MKFIX7_EDITED = {}
MKFIX7_MARK = re.compile(r"PORT ?\(MKFIX7\)")
# ---- MKFIX7 sglang pool (mkfix7/t07_pool) ----
MKFIX7_EDITED.update({
    "sglang/cases_sglang_r1.py": {"why": "MKFIX7: sgl_fix r1 GLM-I6 / GLM-I8 KV pool request from the task's own plan "
                                         "(cases.json / SPEC / DecoderCases defaults; tests/test_sgl_pool_plan.py)",
                                  "hunks": ()},
})
# ---- end MKFIX7 sglang pool ----
# ---- MKFIX7 vLLM context entries (mkfix7/context; REVIEW_fix7 M1) ----
# the harness publishes the deployment's context-carrying metadata (tests/test_context_entries.py); PORT(MKFIX7)-marked
# insertions plus the enumerated replace hunks, verbatim, in fixtures/mkfix7_ctx_hunks.json (each carries an MKFIX7 note)
with open(os.path.join(LAYER, "tests", "fixtures", "mkfix7_ctx_hunks.json")) as _fh:
    _CTX_HUNKS = json.load(_fh)
MKFIX7_EDITED.update({k: {"why": "MKFIX7: the vLLM harness publishes the deployment's context entries "
                                 "(fw_vllm.context_metadata, prefix_live.context_groups, LayerEnv.context_entries)",
                          "hunks": tuple(tuple(h) for h in v)} for k, v in _CTX_HUNKS.items()})
# ---- end MKFIX7 vLLM context entries ----


def _mkfix7(fw, f):
    return MKFIX7_EDITED.get(f"{fw}/{f}")


def _ops(fw, f, old, new):
    """difflib opcodes of proven -> tree, minus MKFIX7_EDITED's own edits (its PORT(MKFIX7)-marked insertions and its
    listed hunks): what the older tables' tests still judge."""
    ops = difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes()
    ed = _mkfix7(fw, f)
    if ed is None:
        return ops
    return [o for o in ops if not (o[0] == "insert" and MKFIX7_MARK.search("".join(new[o[3]:o[4]])))
            and (o[0], "".join(old[o[1]:o[2]]), "".join(new[o[3]:o[4]])) not in set(ed["hunks"])]


def _sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _table():
    with open(FIXTURE) as fh:
        return json.load(fh)


@pytest.mark.parametrize("fw", ["vllm", "sglang"])
def test_vendored_equals_ac592ea6(fw, tmp_path):
    """--proven: the whole package of the GPU campaigns, byte for byte."""
    want = _table()["files"][fw]
    dest = tmp_path / "hooks"
    example_hooks.copy(fw, dest, proven=True)
    got = {f: _sha(os.path.join(dest, f)) for f in sorted(os.listdir(dest))}
    assert got == want


@pytest.mark.parametrize("fw", ["vllm", "sglang"])
def test_tree_package_is_proven_minus_retired(fw, tmp_path):
    """The tree package = the fixture minus exactly RETIRED[fw] plus ADDED[fw]; every kept file byte-identical but
    MK_FIELDS_EDITED."""
    vh = example_hooks.vh()
    want = {f: h for f, h in _table()["files"][fw].items() if f not in vh.RETIRED[fw]}
    assert set(vh.RETIRED[fw]) <= set(_table()["files"][fw])
    assert not set(ADDED[fw]) & set(_table()["files"][fw])
    dest = tmp_path / "hooks"
    example_hooks.copy(fw, dest)
    got = {f: _sha(os.path.join(dest, f)) for f in sorted(os.listdir(dest)) if f not in ADDED[fw]}
    assert set(ADDED[fw]) <= set(os.listdir(dest))
    assert sorted(got) == sorted(want)
    edited = set(MK_FIELDS_EDITED[fw]) | set(CA4_T16_EDITED[fw]) | {k.split("/", 1)[1] for k in MKFIX7_EDITED
                                                                  if k.split("/", 1)[0] == fw}
    assert {f: h for f, h in got.items() if f not in edited} == {f: h for f, h in want.items() if f not in edited}
    assert all(got[f] != want[f] for f in edited)


@pytest.mark.parametrize("fw", ["vllm", "sglang"])
def test_mk_fields_edits_are_insertions(fw):
    """MK_FIELDS_EDITED = the proven bytes plus inserted blocks, each about mk_fields (nothing else changed)."""
    proven = example_hooks.proven_dir(fw) if example_hooks.proven_available() else None
    if proven is None:
        pytest.skip("proven rev not in this checkout")
    vh = example_hooks.vh()
    for f in MK_FIELDS_EDITED[fw]:
        old = open(os.path.join(proven, f)).read().splitlines(True)
        new = open(vh.sources(fw)[f]).read().splitlines(True)
        ops = _ops(fw, f, old, new)
        assert {o[0] for o in ops} <= {"equal", "insert"}, f
        assert all("mk_fields" in "".join(new[j1:j2]) or "PORT (MKCA4-T16)" in "".join(new[j1:j2])
                   for tag, _i1, _i2, j1, j2 in ops if tag == "insert"), f


@pytest.mark.parametrize("fw", ["vllm", "sglang"])
def test_ca4_t16_edits_are_insertions(fw):
    """CA4_T16_EDITED = the proven bytes plus inserted blocks, each PORT (MKCA4-T16)-marked (or, in cases_vllm.py,
    MKSLIM3-T1's mk_fields blocks); nothing of the proven bytes changed."""
    proven = example_hooks.proven_dir(fw) if example_hooks.proven_available() else None
    if proven is None:
        pytest.skip("proven rev not in this checkout")
    vh = example_hooks.vh()
    for f in CA4_T16_EDITED[fw]:
        old = open(os.path.join(proven, f)).read().splitlines(True)
        new = open(vh.sources(fw)[f]).read().splitlines(True)
        ops = _ops(fw, f, old, new)
        assert {o[0] for o in ops} <= {"equal", "insert"}, f
        ins = ["".join(new[j1:j2]) for tag, _i1, _i2, j1, j2 in ops if tag == "insert"]
        assert ins and all("PORT (MKCA4-T16)" in b or (f in MK_FIELDS_EDITED[fw] and "mk_fields" in b)
                           for b in ins), f


@pytest.mark.parametrize("key", sorted(MKFIX7_EDITED))
def test_mkfix7_edits_are_insertions(key):
    """MKFIX7_EDITED = the proven bytes plus inserted blocks, each PORT(MKFIX7)-marked (or marked for another table that
    lists the file: mk_fields / PORT (MKCA4-T16)), plus exactly the enumerated hunks (each present: no stale entry)."""
    fw, _, f = key.partition("/")
    proven = example_hooks.proven_dir(fw) if example_hooks.proven_available() else None
    if proven is None:
        pytest.skip("proven rev not in this checkout")
    vh = example_hooks.vh()
    old = open(os.path.join(proven, f)).read().splitlines(True)
    new = open(vh.sources(fw)[f]).read().splitlines(True)
    ops = difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes()
    hunks = [(t, "".join(old[i1:i2]), "".join(new[j1:j2])) for t, i1, i2, j1, j2 in ops if t != "equal"]
    allowed = set(MKFIX7_EDITED[key]["hunks"])
    assert allowed <= set(hunks), f"{key}: listed hunks not in the diff: {sorted(allowed - set(hunks))[:2]}"

    def marked(b):
        return bool(MKFIX7_MARK.search(b)) or (f in MK_FIELDS_EDITED[fw] and "mk_fields" in b) or \
            (f in CA4_T16_EDITED[fw] and "PORT (MKCA4-T16)" in b)
    bad = [h[:2] + (h[2][:200],) for h in hunks if h not in allowed and not (h[0] == "insert" and marked(h[2]))]
    assert not bad, f"{key}: non-conforming hunks: {bad[:3]}"
    assert any(h[0] == "insert" and MKFIX7_MARK.search(h[2]) for h in hunks) or allowed, f"{key}: no MKFIX7 edit"


@pytest.mark.parametrize("fw", ["vllm", "sglang"])
def test_proven_cli_writes_the_mk_fields_declaration(fw, tmp_path):
    """--proven: hooks/mk_fields.json = proven_mk_fields.json[fw] (the tree writes none)."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run(["python3", "-B", TOOL, "--fw", fw, "--dest", str(tmp_path / "tree")], capture_output=True,
                       text=True, env=env)
    assert r.returncode == 0 and '"mk_fields": null' in r.stdout and not (tmp_path / "tree" / "mk_fields.json").exists()
    if not example_hooks.proven_available():
        pytest.skip("proven rev not in this checkout")
    r = subprocess.run(["python3", "-B", TOOL, "--fw", fw, "--dest", str(tmp_path / "p"), "--proven"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    got = json.load(open(tmp_path / "p" / "mk_fields.json"))
    want = json.load(open(os.path.join(EX, "proven_mk_fields.json")))["frameworks"][fw]["classes"]
    assert got["classes"] == want and got["schema"] == "mk.fields/1"


def test_retired_shims_come_from_the_proven_rev(tmp_path):
    """--shim writes a family shim (tree, or the proven rev for a retired one; refused without --proven)."""
    vh = example_hooks.vh()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    task = tmp_path / "task"
    task.mkdir()
    r = subprocess.run(["python3", "-B", TOOL, "--shim", "decoder_residual_1pool/vllm_mt", "--task", str(task)],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert (task / "layer_hooks.py").read_bytes() == open(os.path.join(EX, "decoder_residual_1pool", "vllm_mt",
                                                                       "layer_hooks.py"), "rb").read()
    for shim in vh.RETIRED_SHIMS:
        assert not os.path.exists(os.path.join(EX, shim, "layer_hooks.py")), shim
        r = subprocess.run(["python3", "-B", TOOL, "--shim", shim, "--task", str(task), "--force"],
                           capture_output=True, text=True, env=env)
        assert r.returncode == 1 and "--proven" in r.stderr, r.stderr
    if not example_hooks.proven_available():
        pytest.skip("proven rev not in this checkout")
    shim = "decoder_attn_indexer_2pool/vllm_tv"
    r = subprocess.run(["python3", "-B", TOOL, "--shim", shim, "--task", str(task), "--proven"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 1 and "exists with other bytes" in r.stderr           # never overwrites silently
    r = subprocess.run(["python3", "-B", TOOL, "--shim", shim, "--task", str(task), "--proven", "--force"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert "vt.install(_D, cv)" in (task / "layer_hooks.py").read_text()


@pytest.mark.parametrize("fw", ["vllm", "sglang"])
def test_fixture_is_the_git_blobs(fw):
    """The committed sha table = the ac592ea6 blobs (skips without git history)."""
    rel = os.path.relpath(os.path.join(EX, fw, "hooks"), LAYER)
    r = subprocess.run(["git", "-C", LAYER, "ls-tree", "--name-only", "ac592ea6", rel + "/"], capture_output=True,
                       text=True, timeout=60)
    if r.returncode != 0 or not r.stdout.strip():
        pytest.skip("ac592ea6 not in this checkout")
    want = _table()["files"][fw]
    assert sorted(os.path.basename(p) for p in r.stdout.split()) == sorted(want)
    for p in r.stdout.split():
        b = subprocess.run(["git", "-C", LAYER, "show", f"ac592ea6:./{rel}/{os.path.basename(p)}"],
                           capture_output=True, timeout=60, check=True).stdout
        assert hashlib.sha256(b).hexdigest() == want[os.path.basename(p)], p


def test_one_source_per_file():
    """No file name in two example dirs; probe_seq.py only in probe_sequences/."""
    vh = example_hooks.vh()
    seen = {}
    for d in (vh.SHARED_DIR, os.path.join(EX, "vllm", "hooks"), os.path.join(EX, "sglang", "hooks")):
        for f in os.listdir(d):
            if f.endswith(".py") and f != "__init__.py":
                assert f not in seen, f"{f} in {seen.get(f)} and {d}"
                seen[f] = d
    assert "probe_seq.py" not in seen
    assert sorted(os.listdir(vh.SHARED_DIR)) == sorted(vh.SHARED)


def test_cli_check_refuse_force(tmp_path):
    py = ["python3", "-B", TOOL, "--fw", "vllm"]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    task = tmp_path / "task"
    r = subprocess.run(py + ["--task", str(task), "--check"], capture_output=True, text=True, env=env)
    assert r.returncode == 1 and '"ok": false' in r.stdout
    assert subprocess.run(py + ["--task", str(task)], capture_output=True, env=env).returncode == 0
    (task / "hooks" / "prune_checkpoint.py").write_text("# the cut\n")          # an extra file stays
    r = subprocess.run(py + ["--task", str(task), "--check"], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and '"extra": ["prune_checkpoint.py"]' in r.stdout
    # MKFIX7: fw_vllm.py is MKFIX7-edited (MKFIX7_EDITED); the refuse / --force check uses a file still byte-identical
    # to the fixture (layer_capture.py), so the restored bytes are still compared with the fixture
    (task / "hooks" / "layer_capture.py").write_text("# edited\n")
    r = subprocess.run(py + ["--task", str(task)], capture_output=True, text=True, env=env)
    assert r.returncode == 1 and "layer_capture.py" in r.stderr and \
        (task / "hooks" / "layer_capture.py").read_text() == "# edited\n"
    assert subprocess.run(py + ["--task", str(task), "--force"], capture_output=True, env=env).returncode == 0
    assert _sha(task / "hooks" / "layer_capture.py") == _table()["files"]["vllm"]["layer_capture.py"]
    assert (task / "hooks" / "prune_checkpoint.py").is_file()
    assert not (task / "hooks" / "__pycache__").exists()
