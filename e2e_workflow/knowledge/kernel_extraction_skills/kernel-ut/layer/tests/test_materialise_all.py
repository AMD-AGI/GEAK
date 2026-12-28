"""Every unit ``tools/vendor_hooks.py`` materialises (MKSLIM3 WP-T5), through its CLI into tmp, == the fixture.

Units (``vendor_hooks.py --list``): the ``<task>/hooks/`` package per framework from the tree and ``--proven``,
every in-tree family shim (``--shim``) and every retired one (``--shim ... --proven``). The fixture
``fixtures/materialised_c3832199.json`` holds the sha256 of every file each unit wrote at c3832199, plus the
MKUT8 / MKGEN / MKE2E rows (``$S/runs/{ut8,gen,e2e}``) and the unit each one was frozen from, so a change of storage
(shared stubs, packs, retirements) must keep every row's unit materialisable with the same bytes. ``--check`` of a
materialised package stays meaningful (0 on the bytes, 1 on a missing / changed file).

The fixture is a snapshot of c3832199 (``python3 -B layer/tests/test_materialise_all.py --write <rev>`` builds it
from git objects; never re-written to make a change pass). A deliberate byte change of an in-tree example file (an
added field, a new WRITTEN FOR label) is stated in ``CHANGED_SINCE_BASE`` with its reason: that unit must still be
written (same file set), every other byte must equal the snapshot.
"""
import hashlib
import json
import os
import subprocess
import sys

import pytest

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOL = os.path.join(LAYER, "tools", "vendor_hooks.py")
FIXTURE = os.path.join(LAYER, "tests", "fixtures", "materialised_c3832199.json")
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
# row -> (framework, unit it was frozen from): MKUT8 / MKGEN / MKE2E (each row's task holds its own hooks/ copy)
ROWS = {
    "T03": ("vllm", "proven", "dsv4_hc_vllm/vllm_mt"),
    "T05": ("sglang", "proven", "dsv4_hc_unfused_sglang/sglang_mt"),
    "T07": ("sglang", "tree", "sglang_dsa_decoder/sglang_mt"),
    "T11": ("vllm", "tree", "decoder_attn_indexer_2pool/vllm_mt"),
    "T13": ("vllm", "tree", "decoder_residual_1pool/vllm_mt"),
    "T15": ("sglang", "tree", "decoder_residual_1pool/sglang_mt"),
    "T16": ("vllm", "tree", "decoder_attn_indexer_2pool/vllm_mt"),
    "T19": ("vllm", "tree", "decoder_attn_indexer_2pool/vllm_mt"),
    "T26": ("vllm", "proven", "decoder_attn_indexer_2pool/vllm_tv"),
}

# "<fw>/<file>" or "shim:<family>/<fw>_<x>" -> why its bytes differ from the base snapshot (tree units only)
_T1 = ("MKSLIM3-T1: kv.mk_fields declared on the KV handle classes (PORT-marked pure insertions, "
       "test_vendor_hooks::test_mk_fields_edits_are_insertions)")
# MKCA4-T16: cases_vllm.py (already _T1 above) gains the same kind of insertions
_CA4 = ("MKCA4-T16: facts/moe_topk.json (the sorted-top-k patch counts its flag reads, prefix_live watches the target "
        "layer, facts_writer writes the fact; PORT-marked pure insertions, test_vendor_hooks::"
        "test_ca4_t16_edits_are_insertions)")
CHANGED_SINCE_BASE = {
    "vllm/cases_vllm.py": _T1,
    "sglang/cases_vllm.py": _T1,
    "sglang/cases_sglang.py": _T1,
    "sglang/cases_sglang_mt.py": _T1,
    "sglang/cases_sglang_r1.py": "MKSLIM3-T1: KNOWN_SHA extended (by insertion) with the mk_fields-edited SGLang files",
    "vllm/prefix_live.py": _CA4,
    "sglang/prefix_live.py": _CA4,
    "vllm/facts_writer.py": _CA4,
    "sglang/facts_writer.py": _CA4,
    "shim:sglang_dsa_decoder/sglang_mt": "MKDRAFT5-3: _install_case_phase (PORT-marked insertion): sequence / fresh "
                                         "steps carry their phase (tests/test_case_phase.py)",
    "shim:decoder_residual_1pool/sglang_mt": "MKDRAFT5-3: _install_case_phase (PORT-marked insertion), as above",
}
# ---- MKFIX7 sglang pool (mkfix7/t07_pool) ----
CHANGED_SINCE_BASE["sglang/cases_sglang_r1.py"] += (
    "; MKFIX7: GLM-I6 / GLM-I8 KV pool request from the task's own plan (cases.json / SPEC / DecoderCases defaults; "
    "PORT(MKFIX7)-marked pure insertions, test_vendor_hooks::test_mkfix7_edits_are_insertions, "
    "tests/test_sgl_pool_plan.py)")
# ---- end MKFIX7 sglang pool ----
# ---- MKFIX7 vLLM context entries ----
for _k in ("vllm/cases_vllm.py", "sglang/cases_vllm.py", "vllm/prefix_live.py", "sglang/prefix_live.py"):
    CHANGED_SINCE_BASE[_k] += ("; MKFIX7: the deployment's context entries (PORT(MKFIX7)-marked insertions + the "
                               "enumerated hunks of fixtures/mkfix7_ctx_hunks.json, test_vendor_hooks)")
for _k in ("vllm/fw_vllm.py", "sglang/fw_vllm.py"):
    CHANGED_SINCE_BASE[_k] = ("MKFIX7: has_context / first_context / context_metadata (PORT(MKFIX7)-marked insertion; "
                              "tests/test_context_entries.py)")
# ---- end MKFIX7 vLLM context entries ----
# "<fw>/<file>" added to a tree package since the base snapshot -> why (a NEW example, no OLD / proven original)
ADDED_SINCE_BASE = {"sglang/fw_sglang_draft.py": "MKDRAFT-3: the drafter capture-hook example (WRITTEN FOR SGLang "
                                                  "ca4bedfffa; tests/test_fw_sglang_draft.py)",
                    "shim:sglang_dsa_draft/sglang_draft": "MKDRAFT3 G3: the drafter family shim (WRITTEN FOR SGLang "
                                                          "ca4bedfffa; tests/test_draft_shim.py)"}
# files a --proven package writes beyond the proven rev's bytes -> why (checked against their tree source)
PROVEN_OVERLAY = {"mk_fields.json": "MKSLIM3-T1: layer/examples/proven_mk_fields.json, the proven classes' mk_fields "
                                    "declaration by class name (the proven bytes stay immutable)"}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _run(*args):
    r = subprocess.run([sys.executable, "-B", TOOL] + list(args), capture_output=True, text=True, env=ENV,
                       timeout=300)
    return r.returncode, r.stdout, r.stderr


def _listing(proven):
    rc, out, err = _run("--list", *(["--proven"] if proven else []))
    assert rc == 0, err
    return json.loads(out.split("VENDOR_HOOKS: ", 1)[1])


def _dir_shas(d):
    return {f: _sha(open(os.path.join(d, f), "rb").read()) for f in sorted(os.listdir(d))}


def materialise(mode, tmp):
    """{"packages": {fw: {file: sha}}, "shims": {shim: sha}} of one mode ("tree" / "proven"), via the CLI."""
    flag = ["--proven"] if mode == "proven" else []
    lst = _listing(mode == "proven")
    out = {"packages": {}, "shims": {}}
    for fw in sorted(lst["packages"]):
        dest = os.path.join(tmp, mode, fw, "hooks")
        rc, _, err = _run("--fw", fw, "--dest", dest, *flag)
        assert rc == 0, err
        out["packages"][fw] = _dir_shas(dest)
    for shim in lst["shims"]:
        task = os.path.join(tmp, mode, "shim", shim)
        os.makedirs(task)
        rc, _, err = _run("--shim", shim, "--task", task, *flag)
        assert rc == 0, err
        out["shims"][shim] = _sha(open(os.path.join(task, "layer_hooks.py"), "rb").read())
    return out


def _fixture():
    with open(FIXTURE) as fh:
        return json.load(fh)


def _proven_or_skip():
    r = subprocess.run(["git", "-C", LAYER, "cat-file", "-e", "6b20dde5b2acefc751f38d4e3038f85b9a9e9aca^{commit}"],
                       capture_output=True, timeout=60)
    if r.returncode != 0:
        pytest.skip("proven rev not in this checkout's git history")


def _drop_changed(units):
    pk = {fw: {f: h for f, h in files.items() if f"{fw}/{f}" not in CHANGED_SINCE_BASE}
          for fw, files in units["packages"].items()}
    sh = {s: h for s, h in units["shims"].items() if f"shim:{s}" not in CHANGED_SINCE_BASE}
    names = ({fw: sorted(files) for fw, files in units["packages"].items()}, sorted(units["shims"]))
    return {"packages": pk, "shims": sh}, names


def test_tree_units_byte_identical(tmp_path):
    units = materialise("tree", str(tmp_path))
    for k in ADDED_SINCE_BASE:                         # the added files are written, and nothing else is new
        if k.startswith("shim:"):                      # an added family shim unit (MKDRAFT3 G3)
            assert k[5:] in units["shims"], k
            del units["shims"][k[5:]]
            continue
        fw, _, f = k.partition("/")
        assert f in units["packages"][fw], k
        del units["packages"][fw][f]
    got, got_names = _drop_changed(units)
    want, want_names = _drop_changed(_fixture()["tree"])
    assert got_names == want_names                     # same units, same file set
    assert got == want


def test_proven_units_byte_identical(tmp_path):
    _proven_or_skip()
    got = materialise("proven", str(tmp_path))
    vh = _vh()
    for fw, files in got["packages"].items():
        for name in PROVEN_OVERLAY:                    # the overlay is written, and is the tree's declaration for fw
            ref = os.path.join(str(tmp_path), "overlay", fw)
            os.makedirs(ref)
            want = vh.write_fields(fw, ref, vh.PROVEN_REV)
            assert os.path.basename(want) == name and files.pop(name) == _sha(open(want, "rb").read()), (fw, name)
    assert got == _fixture()["proven"]


def test_every_row_has_its_unit():
    """Every ut8 / gen / e2e row's framework package + shim is a fixture unit of the mode it was frozen from; the
    tree package is the proven one minus exactly the retired files (same bytes)."""
    fx = _fixture()
    for row, (fw, mode, shim) in ROWS.items():
        assert fw in fx[mode]["packages"] and shim in fx[mode]["shims"], row
    ret = _listing(False)["proven_only"]
    for fw, files in fx["tree"]["packages"].items():
        proven = fx["proven"]["packages"][fw]
        assert {f: h for f, h in proven.items() if f not in ret["packages"][fw]} == files, fw
    assert sorted(set(fx["proven"]["shims"]) - set(fx["tree"]["shims"])) == sorted(ret["shims"])


def _vh():
    import importlib.util
    spec = importlib.util.spec_from_file_location("_t5_vendor_hooks", TOOL)
    vh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vh)
    return vh


def from_git(vh, tree_rev, retired_from_tree=True):
    """The units at ``tree_rev`` (tree mode: minus the retired files / shims) and at the proven rev, from git."""
    def units(rev, drop):
        return {"packages": {fw: {f: _sha(b) for f, b in vh.package(fw, rev).items() if f not in drop.get(fw, ())}
                             for fw in vh.FRAMEWORKS},
                "shims": {s: _sha(vh.shim_bytes(s, rev)) for s in vh.shims(rev)
                          if s not in drop.get("shims", ())}}
    drop = dict(vh.RETIRED, shims=vh.RETIRED_SHIMS) if retired_from_tree else {}
    return {"tree": units(tree_rev, drop), "proven": units(vh.PROVEN_REV, {})}


def test_fixture_is_the_base_blobs():
    """The snapshot = the git objects of its base (tree units) and of the proven rev (skips without history)."""
    fx = _fixture()
    r = subprocess.run(["git", "-C", LAYER, "cat-file", "-e", fx["base"] + "^{commit}"], capture_output=True,
                       timeout=60)
    if r.returncode != 0:
        pytest.skip(f"{fx['base']} not in this checkout")
    _proven_or_skip()
    assert from_git(_vh(), fx["base"]) == {"tree": fx["tree"], "proven": fx["proven"]}


@pytest.mark.parametrize("fw", ["vllm", "sglang"])
def test_check_of_a_materialised_package(fw, tmp_path):
    """--check: 0 on the materialised bytes; 1 when a file is changed or missing; a tree package checked against
    --proven reports exactly the retired files missing."""
    dest = str(tmp_path / "hooks")
    assert _run("--fw", fw, "--dest", dest)[0] == 0
    assert _run("--fw", fw, "--dest", dest, "--check")[0] == 0
    victim = sorted(_fixture()["tree"]["packages"][fw])[1]
    p = os.path.join(dest, victim)
    data = open(p, "rb").read()
    with open(p, "wb") as fh:
        fh.write(data + b"\n")
    rc, out, _ = _run("--fw", fw, "--dest", dest, "--check")
    assert rc == 1 and json.loads(out.split(": ", 1)[1])["differs"] == [victim]
    os.unlink(p)
    rc, out, _ = _run("--fw", fw, "--dest", dest, "--check")
    assert rc == 1 and json.loads(out.split(": ", 1)[1])["missing"] == [victim]
    with open(p, "wb") as fh:
        fh.write(data)
    _proven_or_skip()
    rc, out, _ = _run("--fw", fw, "--dest", dest, "--check", "--proven")
    st = json.loads(out.split(": ", 1)[1])
    changed = sorted(k.split("/", 1)[1] for k in CHANGED_SINCE_BASE if k.startswith(fw + "/"))
    assert rc == 1 and st["differs"] == changed and st["missing"] == sorted(_listing(False)["proven_only"]["packages"][fw])


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--write":
    doc = dict(from_git(_vh(), sys.argv[2]), base=sys.argv[2],
               how="tests/test_materialise_all.py --write <base>: sha256 of every file vendor_hooks.py writes per "
                   "unit, tree units from git objects at <base>, proven units at vendor_hooks.PROVEN_REV")
    with open(FIXTURE, "w") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(FIXTURE)
