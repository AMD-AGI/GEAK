"""skills/layer-direct/tools/prepare_direct.py (method tool): the prepared workspace passes DG-1; keep / restore."""
import ast
import importlib.util
import json
import os
import subprocess

import pytest

import direct_fakes as F

TOOLS = os.path.join(F.LA, "skills", "layer-direct", "tools")
PATCH = {"tol": 0.0123, "numerics.layer_tol": 0.0123, "numerics.layer_tol_derivation": {"derived": 0.2}}


def _tool():
    spec = importlib.util.spec_from_file_location("_t_prepare_direct", os.path.join(TOOLS, "prepare_direct.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def prepared(tmp_path):
    pd = _tool()
    task = F.make_task(str(tmp_path))
    contract = F.make_contract(str(tmp_path))
    cv = str(tmp_path / "contract.json")
    with open(cv, "w") as fh:
        json.dump({"ok": True, "stage": "contract", "meta_patch": PATCH}, fh)
    rt = F.make_runtime(str(tmp_path))
    r = pd.prepare(task, str(tmp_path / "direct"), cv, contract, runtime=rt)
    return pd, task, contract, rt, r, tmp_path


def test_prepare_writes_git_workspace_with_patch(prepared):
    pd, task, contract, rt, r, tmp = prepared
    assert r["ok"], r["problems"]
    ws = r["workspace"]
    assert os.path.isdir(os.path.join(ws, ".git")) and r["commit"]
    with open(os.path.join(ws, "meta.json")) as fh:
        meta = json.load(fh)
    assert meta["tol"] == 0.0123 and meta["numerics"]["layer_tol"] == 0.0123
    for f in ("mk_adapter.py", "mk_kv_layout.json", "mk_guard.json", "mk_runtime/guard.py"):
        assert os.path.exists(os.path.join(ws, "kernel_src", f)), f
    assert r["device_functions"] == ["stage_qkv", "stage_attn", "stage_moe"]
    assert os.path.isfile(os.path.join(str(tmp), "direct", "prepare.json"))


def test_prepared_workspace_passes_oracle(prepared, monkeypatch):
    pd, task, contract, rt, r, tmp = prepared
    with F.judge_modules() as (dg, _):
        assert dg.oracle_problems(task, r["workspace"], PATCH) == ([], [])


def test_prepare_refuses_without_ok_contract_verdict(tmp_path):
    pd = _tool()
    task = F.make_task(str(tmp_path))
    contract = F.make_contract(str(tmp_path))
    cv = str(tmp_path / "contract.json")
    with open(cv, "w") as fh:
        json.dump({"ok": False}, fh)
    r = pd.prepare(task, str(tmp_path / "direct"), cv, contract, runtime=F.make_runtime(str(tmp_path)))
    assert not r["ok"] and "not an ok Contract verdict" in r["problems"][0]
    assert not os.path.exists(str(tmp_path / "direct" / "workspace"))


def test_keep_and_restore(prepared):
    pd, task, contract, rt, r, tmp = prepared
    ws = r["workspace"]
    ks = os.path.join(ws, "kernel_src")
    F.write(os.path.join(ks, "mk_moe.py"), "# round 1\n")
    sha1 = pd.tree_sha(ks)
    k1 = pd.keep(ws, sha1)
    assert k1["ok"] and k1["commit"]
    F.write(os.path.join(ks, "mk_moe.py"), "# round 2\n")
    F.write(os.path.join(ks, "extra.py"), "x = 1\n")
    assert not pd.keep(ws, sha1)["ok"]                  # not the gated tree
    k2 = pd.keep(ws, sha1, restore=k1["commit"])
    assert k2["ok"] and not os.path.exists(os.path.join(ks, "extra.py"))
    assert open(os.path.join(ks, "mk_moe.py")).read() == "# round 1\n"


def test_cli_default_subcommand(prepared):
    pd, task, contract, rt, r, tmp = prepared
    assert pd.main(["--task-snapshot", task, "--contract-verdict", "/nonexistent", "--contract", contract,
                    "--runtime", rt, "--out", str(tmp / "other")]) == 1    # "prepare" is the default subcommand
    cv = str(tmp / "contract.json")
    with pytest.raises(SystemExit):                                        # workspace exists, no --force
        pd.main(["prepare", "--task-snapshot", task, "--contract-verdict", cv, "--contract", contract,
                 "--runtime", rt, "--out", str(tmp / "direct")])


def test_isa_reader_drift():
    """The tool's isa_resources and the judge's moved copy parse the same dump the same way (AST-equal bodies)."""
    tool = ast.parse(open(os.path.join(TOOLS, "isa_resources.py")).read())
    judge = ast.parse(open(os.path.join(F.JUDGE, "direct_gate.py")).read())
    for name in ("parse_isa", "memory_ops", "read_dump"):
        a = next(n for n in tool.body if isinstance(n, ast.FunctionDef) and n.name == name)
        b = next(n for n in judge.body if isinstance(n, ast.FunctionDef) and n.name == name)
        assert ast.unparse(a) == ast.unparse(b), name


def test_isa_resources_cli(tmp_path):
    """MKREV: `python3 -B isa_resources.py <dump dir>` prints the per-kernel resources (it printed nothing before);
    an empty dump dir is an error, not a silent pass."""
    import subprocess
    import sys
    d = tmp_path / "dump"
    d.mkdir()
    tool = os.path.join(TOOLS, "isa_resources.py")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "-B", tool, str(d)], capture_output=True, text=True, env=env)
    assert r.returncode != 0
    (d / "k_final_isa.s").write_text(".amdhsa_kernel kern\n .amdhsa_next_free_vgpr 64\n .amdhsa_group_segment_fixed_size "
                                     "1024\n.end_amdhsa_kernel\n")
    r = subprocess.run([sys.executable, "-B", tool, str(d)], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    import json
    got = json.loads(r.stdout)
    assert got["kern"]["vgpr"] == 64 and got["kern"]["lds_bytes"] == 1024


def test_prepare_waits_for_an_overlapping_run(prepared):
    """MKE2E T11: two overlapping runs of the same prepare command must not rmtree each other's workspace."""
    import fcntl
    import threading
    pd, task, contract, rt, r, tmp = prepared
    out = str(tmp / "direct")
    cv = str(tmp / "contract.json")
    done = []
    with open(os.path.join(out, ".prepare.lock"), "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        th = threading.Thread(target=lambda: done.append(pd.prepare(task, out, cv, contract, runtime=rt, force=True)))
        th.start()
        th.join(1.5)
        assert not done, "prepare ran while another prepare of the same OUT held the lock"
        fcntl.flock(lk, fcntl.LOCK_UN)
    th.join(60)
    assert done and done[0]["ok"], done


def test_fields_default_writes_nothing(prepared):
    """MKSLIM3-T1: no hooks/mk_fields.json, no opt-in -> no kernel_src/mk_fields.json (the launchers then read only
    what each KV handle declares)."""
    pd, task, contract, rt, r, tmp = prepared
    assert r["fields"] == {"file": None, "classes": [], "legacy": False}
    assert not os.path.exists(os.path.join(r["workspace"], "kernel_src", "mk_fields.json"))


def test_fields_legacy_opt_in_and_hooks_declaration(tmp_path, monkeypatch):
    """--legacy-fields (or MK_LEGACY_FIELDS=1): kernel_src/mk_fields.json ``legacy`` = knowledge/op_templates/
    legacy_fields.json ops, recorded as deprecated; a task's hooks/mk_fields.json ``classes`` (vendor_hooks --proven)
    is copied; the workspace still passes DG-1 and the file is in the first commit."""
    pd = _tool()
    task = F.make_task(str(tmp_path))
    F.write(os.path.join(task, "hooks", "mk_fields.json"),
            json.dumps({"schema": "mk.fields/1", "classes": {"DecodeKV": {"cache": "cache"}}}))
    contract = F.make_contract(str(tmp_path))
    cv = str(tmp_path / "contract.json")
    with open(cv, "w") as fh:
        json.dump({"ok": True, "stage": "contract", "meta_patch": PATCH}, fh)
    rt = F.make_runtime(str(tmp_path))
    monkeypatch.delenv(pd.LEGACY_ENV, raising=False)
    r = pd.prepare(task, str(tmp_path / "a"), cv, contract, runtime=rt)
    assert r["ok"] and r["fields"]["file"] == "kernel_src/mk_fields.json" and r["fields"]["classes"] == ["DecodeKV"]
    doc = json.load(open(os.path.join(r["workspace"], "kernel_src", "mk_fields.json")))
    assert doc["classes"] == {"DecodeKV": {"cache": "cache"}} and "legacy" not in doc
    monkeypatch.setenv(pd.LEGACY_ENV, "1")
    r = pd.prepare(task, str(tmp_path / "b"), cv, contract, runtime=rt)
    doc = json.load(open(os.path.join(r["workspace"], "kernel_src", "mk_fields.json")))
    want = json.load(open(pd.LEGACY_FIELDS))["ops"]
    assert r["fields"]["legacy"] and "DEPRECATED" in r["fields"]["note"] and doc["legacy"] == want
    tracked = subprocess.run(["git", "-C", r["workspace"], "ls-files", "kernel_src/mk_fields.json"],
                             capture_output=True, text=True).stdout
    assert tracked.strip() == "kernel_src/mk_fields.json"
    with F.judge_modules() as (dg, _):
        assert dg.oracle_problems(task, r["workspace"], PATCH) == ([], [])
    monkeypatch.delenv(pd.LEGACY_ENV)
    assert pd.legacy_requested(True) and not pd.legacy_requested(False)
    F.write(os.path.join(task, "hooks", "mk_fields.json"), json.dumps({"classes": {"DecodeKV": "cache"}}))
    with pytest.raises(SystemExit, match="classes"):
        pd.prepare(task, str(tmp_path / "c"), cv, contract, runtime=rt)
