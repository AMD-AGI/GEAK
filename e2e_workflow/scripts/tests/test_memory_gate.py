"""The memory gate of a region UT (fusion UT contract rule 10): budget, per-case extra, gate, hand-back (no GPU)."""
import io
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import fusion_handback as fh  # noqa: E402
import harness_lib as h  # noqa: E402
import mem_budget  # noqa: E402
import mp_harness  # noqa: E402

SGLANG_LOG = """\
[2026-11-26 06:05:04 TP0 EP0 PID1] Load weight begin. avail mem=278.12 GB
[2026-11-26 06:05:34 TP0 EP0 PID1] Memory pool end. avail mem=45.13 GB
[2026-11-26 06:05:34 TP1 EP1 PID2] Memory pool end. avail mem=45.07 GB
[2026-11-26 06:06:44 TP1 EP1 PID2] Capture draft decode CUDA graph end. elapsed=3.51 s, mem usage=1.15 GB, avail mem=31.15 GB.
[2026-11-26 06:06:46 TP0 EP0 PID1] Capture draft extend CUDA graph end. elapsed=2.14 s, mem usage=2.52 GB, avail mem=27.54 GB.
"""


def test_budget_is_a_share_of_the_smallest_headroom_left_after_start_up():
    res = mem_budget.budget(SGLANG_LOG, frac=0.05)
    assert (res["per_rank_avail_gb"], res["min_avail_gb"], res["max_extra_mem_mb"]) == (
        {"0": 27.54, "1": 31.15}, 27.54, round(0.05 * 27.54 * 1024, 1))


def test_budget_cli_writes_the_record_and_fails_without_memory_lines(tmp_path):
    log = tmp_path / "server.log"
    log.write_text(SGLANG_LOG)
    out = tmp_path / "mem_budget.json"
    assert mem_budget.main(["--log", str(log), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["max_extra_mem_mb"] > 0
    empty = tmp_path / "empty.log"
    empty.write_text("nothing here\n")
    assert mem_budget.main(["--log", str(empty)]) == 1


def test_extra_mem_is_the_larger_of_the_allocator_and_the_device_deltas():
    assert h.extra_mem_mb({"peak_mb": 100, "device_mb": 120}, {"peak_mb": 400, "device_mb": 150}) == 300
    assert h.extra_mem_mb({"peak_mb": 100, "device_mb": 100}, {"peak_mb": 100, "device_mb": 2148}) == 2048
    assert h.extra_mem_mb({"peak_mb": 500, "device_mb": 500}, {"peak_mb": 100, "device_mb": 100}) == 0
    assert h.extra_mem_mb({}, {"peak_mb": 1}) is None


def _gate(per_case, budget):
    meta = {"acceptance": {"max_extra_mem_mb": budget}} if budget is not None else {}
    buf = io.StringIO()
    return h.memory_gate(per_case, meta, out=buf), buf.getvalue()


def test_memory_gate_fails_the_worst_case_over_the_budget_and_prints_the_protocol():
    rows = [{"sig": "decode_bs16", "extra_mem_mb": 12.0}, {"sig": "prefill_32768", "extra_mem_mb": 6144.0}]
    res, text = _gate(rows, 1410.0)
    assert res["status"] == "FAIL" and res["worst"] == "prefill_32768"
    assert "GEAK_EXTRA_MEM_MB=6144.0 budget_mb=1410.0 worst=prefill_32768" in text and "MEMORY: FAIL" in text
    res, text = _gate(rows[:1], 1410.0)
    assert res["status"] == "PASS" and "MEMORY: PASS" in text


def test_memory_gate_without_budget_or_measurement_does_not_fail():
    assert _gate([{"sig": "a", "extra_mem_mb": 9999.0}], None)[0]["status"] == "PASS"
    res, text = _gate([{"sig": "a"}], 100.0)
    assert res["status"] == "UNMEASURED" and "MEMORY: UNMEASURED" in text


def test_mp_harness_reports_the_memory_lines_and_the_cpu_run_is_unmeasured():
    res = {"world_size": 1, "cases": [], "correctness": "pass", "error": "", "geomean_speedup": 1.0,
           "memory": "fail", "extra_mem_mb": 6144.0, "budget_mb": 1410.0, "memory_worst": "prefill_32768"}
    lines = mp_harness.report(res)
    assert {"GEAK_EXTRA_MEM_MB=6144.0 budget_mb=1410.0 worst=prefill_32768", "MEMORY: FAIL"} <= set(lines)
    assert mp_harness._extra({"peak_mb": 10, "device_mb": 10}, {"peak_mb": 10, "device_mb": 3000}) == 2990
    assert mp_harness._extra({}, {"peak_mb": 1, "device_mb": 1}) is None


def _handback(root, ut):
    t, hb = os.path.join(root, "task"), os.path.join(root, "hb")
    files = {f"{t}/meta.json": {"fusion_contract": True, "candidate_bind": {"file": "kernel_src/fused.py"},
                                "acceptance": {"min_speedup": 1.0, "max_extra_mem_mb": 1410.0}},
             f"{hb}/support.json": {"phases": ["prefill_chunk"], "m_range": "1-32768", "refusals": []},
             f"{hb}/ut_result.json": ut, f"{hb}/notes.md": "design\n",
             f"{t}/kernel_src/fused.py": "def run(x):\n    return x\n", f"{hb}/kernel_src/fused.py": "def run(x):\n    return x\n"}
    for path, data in files.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(data if isinstance(data, str) else json.dumps(data))
    # The hand-back's UT evidence counts only when bound to this candidate's kernel_src/ digest.
    with open(f"{hb}/ut_result.json", "w") as f:
        json.dump({**ut, "candidate_digest": fh.candidate_digest(f"{hb}/kernel_src")}, f)
    return t, hb


def test_handback_memory_gate_rejects_over_budget_passes_within_and_warns_unmeasured():
    for ut, ok, needle in [({"extra_mem_mb": 6144.0}, False, "max_extra_mem_mb"), ({"extra_mem_mb": 64.0}, True, None),
                           ({}, True, "extra_mem_mb")]:
        with tempfile.TemporaryDirectory() as d:
            res = fh.check(*_handback(d, {"correctness": "pass", "final_weighted": 1.77, **ut}))
            assert res["ok"] is ok, res
            if needle:
                assert any(needle in m for m in res["problems"] + res["warnings"]), res


def test_measure_call_memory_reads_the_allocator_and_device_deltas(monkeypatch):
    class Cuda:
        def __init__(self, on):
            self.on, self.free, self.alloc, self.peak = on, 10 * 2 ** 30, 2 ** 30, 0

        def is_available(self):
            return self.on

        def synchronize(self):
            pass

        def mem_get_info(self):
            return self.free, 64 * 2 ** 30

        def memory_allocated(self):
            return self.alloc

        def reset_peak_memory_stats(self):
            self.peak = self.alloc

        def max_memory_allocated(self):
            return self.peak

    class Torch:
        def __init__(self, on):
            self.cuda = Cuda(on)

    off = Torch(False)
    monkeypatch.setattr(h, "_torch", lambda: off)
    assert h.measure_call_memory(lambda: None) == {}
    on = Torch(True)
    monkeypatch.setattr(h, "_torch", lambda: on)

    def call():                       # 256 MB through the allocator, 512 MB of device memory in all
        on.cuda.peak += 256 * 2 ** 20
        on.cuda.free -= 512 * 2 ** 20
        return object()
    assert h.measure_call_memory(call) == {"peak_mb": 256.0, "device_mb": 512.0}
