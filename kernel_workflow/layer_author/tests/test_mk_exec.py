"""tools/mk_exec.py (MKRUN-1): deterministic exec for layer_author.js -- receipts, exactly-once per id, timeouts.

The JS side of the receipt (sha256 / canon / receiptProblem) is checked against this file in test_layer_author_js.mjs.
"""
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time

import pytest

import direct_fakes as F

LA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MKX = os.path.join(LA, "tools", "mk_exec.py")
PREP = os.path.join(LA, "skills", "layer-direct", "tools", "prepare_direct.py")


def _mod():
    spec = importlib.util.spec_from_file_location("_t_mk_exec", MKX)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


X = _mod()


def cli(*a, timeout=120):
    p = subprocess.run([sys.executable, "-B", MKX, *a], capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout


def receipt(out):
    line = [x for x in out.splitlines() if x.startswith("MK_EXEC_RECEIPT ")][-1]
    return json.loads(line[len("MK_EXEC_RECEIPT "):])


@pytest.fixture
def session(tmp_path):
    rc, out = cli("session", "--root", str(tmp_path / "exec"), "--prefix", "t")
    assert rc == 0
    s = json.loads(out.strip().split("MK_EXEC_SESSION ", 1)[1])
    assert s["digest"] == X.session_digest(s["session"])
    return s["session"]


def test_sessions_are_fresh(tmp_path):
    a = cli("session", "--root", str(tmp_path), "--prefix", "p")[1]
    b = cli("session", "--root", str(tmp_path), "--prefix", "p")[1]
    assert a != b and os.path.basename(json.loads(a.split(" ", 1)[1])["session"]).startswith("p_")


def test_run_receipt_binds_exit_json_command(session, tmp_path):
    jf = tmp_path / "v.json"
    cmd = f"echo hello; printf '%s' '{{\"ok\": false, \"t\": 0.425078, \"p\": [\"x\"]}}' > {jf}; exit 5"
    rc, out = cli("run", "--session", session, "--id", "0001_a", "--json", str(jf), "--cmd", cmd)
    r = receipt(out)
    assert rc == 5 and r["exit"] == 5 and r["json"] == {"ok": False, "t": 0.425078, "p": ["x"]}
    assert "hello" in r["tail"] and r["tail_sha"] == X.sha(r["tail"]) and r["cmd"] == cmd
    assert r["digest"] == X.receipt_digest(session, "0001_a", cmd, 5, r["json"], r["tail_sha"])
    assert r["digest"] != X.receipt_digest(session, "0001_a", cmd, 0, r["json"], r["tail_sha"])   # T07: exit 5 vs 0
    assert r["digest"] != X.receipt_digest(session, "0001_a", cmd + " ", 5, r["json"], r["tail_sha"])
    assert r["digest"] != X.receipt_digest(session, "0001_a", cmd, 5, dict(r["json"], ok=True), r["tail_sha"])
    assert r["digest"] != X.receipt_digest(session, "0002_a", cmd, 5, r["json"], r["tail_sha"])


def test_same_id_never_runs_twice(session, tmp_path):
    cnt = tmp_path / "n"
    cmd = f"echo x >> {cnt}"
    r1 = receipt(cli("run", "--session", session, "--id", "0001_c", "--cmd", cmd)[1])
    r2 = receipt(cli("run", "--session", session, "--id", "0001_c", "--cmd", cmd)[1])
    assert r1 == r2 and cnt.read_text() == "x\n"
    rc, out = cli("show", "--session", session, "--id", "0001_c")
    assert rc == 0 and receipt(out) == r1
    rc, out = cli("run", "--session", session, "--id", "0001_c", "--cmd", cmd + " # other")
    assert rc == X.EXIT_ID_REUSED and "MK_EXEC_RECEIPT" not in out and cnt.read_text() == "x\n"


def test_overlapping_double_invoke_runs_once(session, tmp_path):
    """MKE2E T11: a runner that issues a non-idempotent command twice (overlapping). Plain: the second invocation fails
    (mkdir: File exists, the FileExistsError class); through mk_exec: one run, both invocations get its receipt."""
    raw = f"mkdir {tmp_path / 'raw'} && sleep 1"
    ps = [subprocess.Popen(["bash", "-c", raw]) for _ in range(2)]
    assert sorted(p.wait() for p in ps) == [0, 1]           # the hazard without the wrapper
    d = tmp_path / "wrapped"
    cmd = f"mkdir {d} && echo made >> {tmp_path / 'log'} && sleep 1"
    args = [sys.executable, "-B", MKX, "run", "--session", session, "--id", "0003_prep", "--cmd", cmd]
    ps = [subprocess.Popen(args, stdout=subprocess.PIPE, text=True) for _ in range(2)]
    outs = [p.communicate(timeout=60)[0] for p in ps]
    assert [p.returncode for p in ps] == [0, 0]
    assert receipt(outs[0]) == receipt(outs[1]) and (tmp_path / "log").read_text() == "made\n"


def test_prepare_direct_double_invoke_keeps_the_agents_edits(session, tmp_path):
    """prepare_direct --force (flock, 3d4d97af) serialises an overlap but a LATE second run still rebuilds the workspace
    (the fusion_engineer's first edits are gone); through mk_exec the second invocation replays and rebuilds nothing."""
    task = F.make_task(str(tmp_path))
    contract = F.make_contract(str(tmp_path))
    cv = str(tmp_path / "contract.json")
    with open(cv, "w") as fh:
        json.dump({"ok": True, "stage": "contract", "meta_patch": {"tol": 0.0123, "numerics.layer_tol": 0.0123}}, fh)
    rt = F.make_runtime(str(tmp_path))
    out = str(tmp_path / "direct")
    cmd = (f"{sys.executable} -B {PREP} --task-snapshot {task} --contract-verdict {cv} --contract {contract} "
           f"--runtime {rt} --out {out} --force")
    pj = os.path.join(out, "prepare.json")
    r1 = receipt(cli("run", "--session", session, "--id", "0007_prepare_direct", "--json", pj, "--cmd", cmd)[1])
    assert r1["exit"] == 0 and r1["json"]["ok"], r1["tail"]
    edit = os.path.join(r1["json"]["workspace"], "kernel_src", "AGENT_EDIT.py")
    with open(edit, "w") as fh:
        fh.write("# fusion_engineer work\n")
    r2 = receipt(cli("run", "--session", session, "--id", "0007_prepare_direct", "--json", pj, "--cmd", cmd)[1])
    assert r2 == r1 and os.path.isfile(edit)                 # replayed: nothing rebuilt
    assert subprocess.run(["bash", "-c", cmd], capture_output=True).returncode == 0
    assert not os.path.isfile(edit)                          # a plain re-run (old runner) wipes the agent's work


def test_timeout_stops_own_process_group(session, tmp_path):
    t0 = time.time()
    rc, out = cli("run", "--session", session, "--id", "0004_t", "--timeout", "1",
                  "--cmd", f"sleep 60 & echo $! > {tmp_path / 'pid'}; sleep 60")
    r = receipt(out)
    assert rc == X.EXIT_TIMEOUT and r["exit"] == X.EXIT_TIMEOUT and time.time() - t0 < 45 and "timeout" in r["tail"]
    pid = int((tmp_path / "pid").read_text())
    time.sleep(0.5)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)                                      # the background child of the group is gone too


def test_refusals(session, tmp_path):
    assert cli("run", "--session", str(tmp_path), "--id", "0001_x", "--cmd", "true")[0] == X.EXIT_NO_SESSION
    assert cli("run", "--session", session, "--id", "bad id/..", "--cmd", "true")[0] == X.EXIT_NO_SESSION
    rc, out = cli("show", "--session", session, "--id", "0009_none")
    assert rc == X.EXIT_PENDING and "MK_EXEC_PENDING" in out


def test_json_only_objects(session, tmp_path):
    for i, (text, want) in enumerate([("[1]", None), ('{"a": NaN}', None), ("{", None), ('{"a": 1}', {"a": 1})]):
        jf = tmp_path / f"j{i}.json"
        jf.write_text(text)
        r = receipt(cli("run", "--session", session, "--id", f"001{i}_j", "--json", str(jf), "--cmd", "true")[1])
        assert r["json"] == want
    r = receipt(cli("run", "--session", session, "--id", "0019_j", "--json", str(tmp_path / "missing"), "--cmd", "true")[1])
    assert r["json"] is None


@pytest.mark.parametrize("v,want", [
    (1e-05, "0.00001"), (1e-07, "1e-7"), (0.425078, "0.425078"), (1.0, "1"), (-0.0, "0"), (100.0, "100"),
    (1e21, "1e+21"), (1.2345678901234568e20, "123456789012345680000"), (123456789012345678901234, "1.2345678901234569e+23"),
    (5e-324, "5e-324"), (1.7976931348623157e308, "1.7976931348623157e+308"), (0.1 + 0.2, "0.30000000000000004"),
    (2 ** 53, "9007199254740992"), (-1.5e-9, "-1.5e-9"), (float("nan"), "null"), (True, "true"),
])
def test_canon_numbers_are_ecmascript(v, want):
    assert X.canon(v) == want


def test_canon_strings_and_keys():
    assert X.canon({"b": 1, "a": [" ", "\x01", '"\\', "\ud800", "中😀"]}) == \
        '{"a":[" ","\\u0001","\\"\\\\","\\ud800","中😀"],"b":1}'
