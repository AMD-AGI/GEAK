"""MKCENS1: a profiler / HSA abort in a census rank ends the census at once as an environment problem, never as a
pass (before: the rank spun in torch.cuda.synchronize and the leg waited for the full census timeout, 2 x 1800 s).

CPU only: the rank command is a fake python that prints what the real ranks printed in the T07V census
(HSA_STATUS_ERROR_INVALID_PACKET_FORMAT + rocprofv3 caught signal 6) and then hangs."""
import json
import os
import sys
import time
import types

import pytest

import direct_fakes as F

ABORT_LOG = (":0:rocdevice.cpp            :3586: 1323858946742 us:  Callback: Queue 0x7177e1e00000 aborting with error : "
             "HSA_STATUS_ERROR_INVALID_PACKET_FORMAT: The AQL packet is malformed. code: 0x1009\n"
             "W20261224 05:10:04.615630 125042763494976 tool.cpp:3104] [PPID=1][PID=2][TID=3]"
             "[rocprofv3_error_signal_handler] rocprofv3 caught signal 6...\n")

FAKE_RANK = r'''
import os, sys, time, json
mode = os.environ["CENS1_FAKE_MODE"]
leg = os.environ["CENS1_FAKE_LEG"]
rank = os.environ["RANK"]
out = sys.argv[1]
with open(os.environ["CENS1_FAKE_STARTED"], "a") as fh:
    fh.write(f"{leg} {rank}\n")
with open(os.environ["CENS1_FAKE_STARTED"] + ".env", "a") as fh:
    fh.write(f"{leg} {rank} {os.environ.get('DEBUG_CLR_GRAPH_PACKET_CAPTURE')}\n")
print("some framework output: ValueError text that is not an abort", flush=True)
if mode == "abort" and leg != os.environ.get("CENS1_FAKE_ABORT_LEG", leg):
    mode = "ok"                 # the other leg is a normal one
if mode == "abort" and rank == "0":
    time.sleep(0.5)
    sys.stdout.write(os.environ["CENS1_FAKE_ABORT_TEXT"])
    sys.stdout.flush()
if mode == "ok":
    with open(out, "w") as fh:
        json.dump({"rank": int(rank), "cases": [], "harness": {"ok": True}}, fh)
    sys.exit(0)
time.sleep(600)          # the real rank spins in torch.cuda.synchronize
'''


@pytest.fixture
def dg():
    with F.judge_modules() as m:
        yield m[0]


def _fake(dg, monkeypatch, tmp_path, mode, abort_leg=None, text=ABORT_LOG):
    script = tmp_path / "fake_rank.py"
    script.write_text(FAKE_RANK)
    started = tmp_path / "started.txt"
    mp = types.SimpleNamespace(
        _meta=lambda task: {"tp": 2},
        legs=lambda task, meta: (None, "native", "candidate"),
        _leg_env=lambda meta, ov: (2, dict(os.environ, CENS1_FAKE_LEG=ov, DEBUG_CLR_GRAPH_PACKET_CAPTURE="1")))
    monkeypatch.setattr(dg, "_load_mp", lambda task: mp)
    monkeypatch.setattr(dg, "_census_cmd",
                        lambda rocprof, task, d: [sys.executable, "-B", str(script), os.path.join(d, "rank.json")])
    monkeypatch.setenv("CENS1_FAKE_MODE", mode)
    monkeypatch.setenv("CENS1_FAKE_STARTED", str(started))
    monkeypatch.setenv("CENS1_FAKE_ABORT_TEXT", text)
    if abort_leg:
        monkeypatch.setenv("CENS1_FAKE_ABORT_LEG", abort_leg)
    monkeypatch.setattr(dg, "CENSUS_STACK_WAIT_S", 0.2)
    task = tmp_path / "task"
    task.mkdir()
    return str(task), started


@pytest.mark.parametrize("abort_leg", ["native", "candidate"])
def test_abort_ends_census_at_once(dg, monkeypatch, tmp_path, abort_leg):
    task, started = _fake(dg, monkeypatch, tmp_path, "abort", abort_leg)
    t0 = time.monotonic()
    res = dg.census_ranks(task, str(tmp_path / "out"), timeout=300)
    took = time.monotonic() - t0
    assert took < 60, f"census waited {took:.0f} s after an abort"
    ab = res.get("env_abort")
    assert ab and ab["leg"] == abort_leg and ab["rank"] == 0
    assert "HSA_STATUS_ERROR_INVALID_PACKET_FORMAT" in ab["line"]
    assert res["waits"][abort_leg]["reason"] == "abort"
    legs = [ln.split()[0] for ln in started.read_text().splitlines()]
    if abort_leg == "native":
        assert "candidate" not in legs          # the census ends: the other leg is not started
        assert res["waits"]["candidate"] == {"reason": "not_run"}
        assert all(r["error"].startswith("not run: native rank 0 profiler / HSA abort")
                   for r in res["legs"]["candidate"])
        assert all(r["error"] for r in res["harness"]["legs"]["candidate"])
    else:
        assert sorted(legs) == ["candidate", "candidate", "native", "native"]
    rows = res["legs"][abort_leg]
    assert rows[0]["error"].startswith("profiler / HSA abort")
    assert all(r.get("error") for r in rows)  # no rank of the aborted leg counts
    # never a pass: judge_census on this census.json refuses it, and the census leg is no verdict (ENV)
    with open(os.path.join(str(tmp_path / "out"), "census.json")) as fh:
        c = json.load(fh)
    probs = dg.judge_census(c, ["mk_x"])[0]
    assert probs and any("abort" in p for p in probs)


def _census_leg(dg, monkeypatch, tmp_path, task):
    work = tmp_path / "work"
    work.mkdir()
    ws = tmp_path / "ws"
    ws.mkdir()

    def fresh(name):
        d = tmp_path / name
        d.mkdir(exist_ok=True)
        return str(d), dict(os.environ)

    def run(cmd, cwd, env, stdout, stderr):
        dg.census_ranks(task, cmd[cmd.index("--out") + 1], timeout=300)
        return types.SimpleNamespace(returncode=0)
    monkeypatch.setattr(dg.subprocess, "run", run)
    rows, problems, warnings, extra = {}, [], [], {}
    dg._census_leg(fresh, lambda d, e: None, str(work), str(ws), ["mk_x"], rows, problems, warnings, extra)
    return rows, problems


APERTURE = (":0:rocdevice.cpp            :3586: 1 us:  Callback: Queue 0x7177e1e00000 aborting with error : "
            "HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION: The agent attempted to access memory beyond the largest "
            "legal address. code: 0x29\n")


def test_candidate_fault_abort_is_a_census_problem_not_env(dg, monkeypatch, tmp_path):
    """Review BLOCKER 1: a candidate-leg abort without the profiler signature (the candidate's own kernel faulting)
    ends the census at once but is a census problem (FAIL), never an environment no-verdict."""
    task, _ = _fake(dg, monkeypatch, tmp_path, "abort", "candidate", text=APERTURE)
    t0 = time.monotonic()
    rows, problems = _census_leg(dg, monkeypatch, tmp_path, task)
    assert time.monotonic() - t0 < 60
    with open(os.path.join(str(tmp_path / "work"), "census_out", "census.json")) as fh:
        c = json.load(fh)
    assert not c.get("env_abort") and c["abort"]["leg"] == "candidate"
    assert any("MEMORY_APERTURE_VIOLATION" in p and p.startswith("census: candidate rank 0") for p in problems)


def test_native_leg_any_abort_is_env(dg, monkeypatch, tmp_path):
    task, _ = _fake(dg, monkeypatch, tmp_path, "abort", "native", text=APERTURE)
    with pytest.raises(dg.SG.NoVerdict) as ei:
        _census_leg(dg, monkeypatch, tmp_path, task)
    assert "environment" in str(ei.value) and "MEMORY_APERTURE_VIOLATION" in str(ei.value)


@pytest.mark.parametrize("abort_leg", ["native", "candidate"])
def test_census_leg_reports_env_abort_as_no_verdict(dg, monkeypatch, tmp_path, abort_leg):
    task, _ = _fake(dg, monkeypatch, tmp_path, "abort", abort_leg)
    with pytest.raises(dg.SG.NoVerdict) as ei:
        _census_leg(dg, monkeypatch, tmp_path, task)
    msg = str(ei.value)
    assert msg.startswith("no_verdict: census:") and "environment" in msg and "abort" in msg
    assert "INVALID_PACKET_FORMAT" in msg and f"the {abort_leg} leg" in msg


def test_no_abort_marker_waits_for_ranks(dg, monkeypatch, tmp_path):
    """Ordinary error words in a rank log are not an abort: a normal leg runs both legs to completion."""
    task, started = _fake(dg, monkeypatch, tmp_path, "ok")
    res = dg.census_ranks(task, str(tmp_path / "out"), timeout=120)
    assert not res.get("env_abort")
    assert res["waits"]["native"]["reason"] == "done" and res["waits"]["candidate"]["reason"] == "done"
    assert sorted(started.read_text().split("\n")) == ["", "candidate 0", "candidate 1", "native 0", "native 1"]


@pytest.mark.parametrize("line", [
    "HSA_STATUS_ERROR_INVALID_PACKET_FORMAT: The AQL packet is malformed. code: 0x1009",
    "Callback: Queue 0x7f aborting with error : HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION: x code: 0x29",
    "[rocprofv3_error_signal_handler] rocprofv3 caught signal 11...",
    "HSA_STATUS_ERROR_EXCEPTION: An HSAIL operation resulted in a hardware exception. code: 0x1016",
])
def test_abort_marker_lines(dg, line):
    assert dg._census_abort_line("noise\n" + line + "\nmore\n") == line.strip()


@pytest.mark.parametrize("text", [
    "ValueError: bad thing\n", "HSA version 8.20.0 initialized (instance=0)\n",
    "[rocprofv3] tool finalization ::     0.003 sec\n", "",
])
def test_not_abort_lines(dg, text):
    assert dg._census_abort_line(text) is None


def test_census_env_on_every_rank_of_both_legs(dg, monkeypatch, tmp_path):
    """MKCENS1-2: graph packet capture off in every census rank process, both legs alike, over any leg env."""
    assert dg.CENSUS_ENV == {"DEBUG_CLR_GRAPH_PACKET_CAPTURE": "0"}
    task, started = _fake(dg, monkeypatch, tmp_path, "ok")
    res = dg.census_ranks(task, str(tmp_path / "out"), timeout=120)
    assert res["env"] == dg.CENSUS_ENV
    got = sorted(open(str(started) + ".env").read().split("\n"))
    assert got == ["", "candidate 0 0", "candidate 1 0", "native 0 0", "native 1 0"]


def test_scan_marker_split_across_two_scans(dg, tmp_path):
    p = tmp_path / "rank.log"
    p.write_text("x" * 10000 + "\nCallback: Queue 0x7f abor")
    off, hit = dg._census_scan(str(p), 0)
    assert hit is None and off == p.stat().st_size
    with open(p, "a") as fh:
        fh.write("ting with error : HSA_STATUS_ERROR_INVALID_PACKET_FORMAT: The AQL packet is malformed. code: 0x1009\n")
    off2, hit = dg._census_scan(str(p), off)
    assert hit == ("Callback: Queue 0x7f aborting with error : HSA_STATUS_ERROR_INVALID_PACKET_FORMAT: The AQL packet "
                   "is malformed. code: 0x1009") and off2 == p.stat().st_size
    assert dg._census_scan(str(p), off2) == (off2, None)        # nothing new


def test_scan_marker_across_chunk_boundary(dg, tmp_path, monkeypatch):
    monkeypatch.setattr(dg, "CENSUS_SCAN_CHUNK", 64)
    monkeypatch.setattr(dg, "CENSUS_ABORT_OVERLAP", 200)
    line = "W tool.cpp:3104] [rocprofv3_error_signal_handler] rocprofv3 caught signal 6..."
    p = tmp_path / "rank.log"
    p.write_text("y" * 1000 + "\n" + line + "\n" + "z" * 5000 + "\n")
    assert dg._census_scan(str(p), 0)[1] == line


def test_scan_missing_file(dg, tmp_path):
    assert dg._census_scan(str(tmp_path / "nope.log"), 7) == (7, None)


def test_env_abort_classification(dg):
    assert dg._census_env_abort("native", "anything")
    assert dg._census_env_abort("candidate", ABORT_LOG.splitlines()[0])
    assert not dg._census_env_abort("candidate", APERTURE.strip())
    assert not dg._census_env_abort("candidate", "[rocprofv3_error_signal_handler] rocprofv3 caught signal 11...")


def test_scan_reads_in_bounded_chunks(dg, tmp_path, monkeypatch):
    """MKINT1 (review m1): the live _census_scan is the chunked one (no read larger than overlap + chunk), and each
    census helper is defined once (a later duplicate silently replaced the reviewed chunked scan)."""
    import ast
    import builtins
    src = open(dg.__file__).read()
    names = [n.name for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)]
    dup = sorted({n for n in names if names.count(n) > 1})
    assert dup == [], dup
    monkeypatch.setattr(dg, "CENSUS_SCAN_CHUNK", 64)
    monkeypatch.setattr(dg, "CENSUS_ABORT_OVERLAP", 16)
    sizes = []
    real_open = builtins.open

    class _F:
        def __init__(self, fh):
            self.fh = fh

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.fh.close()

        def read(self, n=-1):
            sizes.append(n)
            return self.fh.read(n)

        def __getattr__(self, k):
            return getattr(self.fh, k)

    p = tmp_path / "rank.log"
    p.write_text("x" * 5000 + "\n")
    monkeypatch.setattr(builtins, "open", lambda *a, **k: _F(real_open(*a, **k)) if str(a[0]) == str(p) else real_open(*a, **k))
    assert dg._census_scan(str(p), 0) == (5001, None)
    assert sizes and max(sizes) <= 64 + 16, sizes
