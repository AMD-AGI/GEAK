"""kf_trace_digest.py on a synthetic trace with known answers (+ the muse traces when present)."""
import gzip
import json
import os
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import kf_trace_digest as D

MUSE_POINTS = Path(os.environ.get("GEAK_KF_MUSE_POINTS", "/nonexistent"))


def X(cat, name, ts, dur, pid, tid, **args):
    return {"ph": "X", "cat": cat, "name": name, "ts": ts, "dur": dur, "pid": pid, "tid": tid,
            **({"args": args} if args else {})}


def _dump(path, ev):
    with gzip.open(path, "wt") as f:
        json.dump({"traceEvents": ev}, f)


def synthetic(path: Path):
    """Two DECODE steps of 3 layers x [norm, gemm, add] + one EXTEND step launched eagerly."""
    ev, ts, corr = [], 1000.0, 1
    for _ in range(2):
        start = ts
        for _ in range(3):
            for name, dur in (("rms_norm_kernel", 2.0), ("Cijk_gemm", 10.0), ("add_kernel", 1.0)):
                ev += [X("kernel", name, ts, dur, 1, 7, correlation=corr, stream=7),
                       X("cuda_runtime", "hipGraphLaunch", 10, 1, 9, 9, correlation=corr)]
                corr += 1
                ts += dur + 1.0
        ev.append(X("gpu_user_annotation", "step[DECODE bs=4]", start, ts - start, 1, 7))
        ts += 50
    ev += [X("python_function", "sglang/srt/layers/norm.py(10): forward", 5000, 100, 9, 9),
           X("cpu_op", "aten::mul", 5010, 20, 9, 9), X("cuda_runtime", "hipLaunchKernel", 5015, 2, 9, 9, correlation=999),
           X("kernel", "mul_kernel", ts, 4.0, 1, 7, correlation=999, stream=7),
           X("gpu_user_annotation", "step[EXTEND bs=1]", ts, 8.0, 1, 7)]
    _dump(path, ev)


def test_synthetic_digest(tmp_path):
    pt = tmp_path / "traces" / "de_4"
    pt.mkdir(parents=True)
    for r in (0, 1):
        synthetic(pt / f"123-TP-{r}.trace.json.gz")
    assert D.main(["--trace-dir", str(tmp_path / "traces"), "--out", str(tmp_path / "out")]) == 0
    d = json.loads((tmp_path / "out" / "digest.json").read_text())["groups"]["de_4"]
    assert d["trace"].endswith("TP-0.trace.json.gz")
    dec, ext = d["step_kinds"]["DECODE"], d["step_kinds"]["EXTEND"]
    assert dec["steps"] == 2 and dec["kernels_per_step"] == 9 and dec["busy_us_per_step"] == 39.0
    assert dec["layer_period"]["period"] == 3 and dec["layer_period"]["repeats"] == 3.0
    assert dec["graph_replayed"] is True
    assert dec["short_kernel_share"]["count_frac"] == pytest.approx(2 / 3, abs=1e-3)
    assert dec["idle_frac"] == pytest.approx(1 - 39 / 48, abs=1e-3)
    top = {r["kernel"]: r for r in dec["top_kernels"]}
    assert top["Cijk_gemm"]["calls_per_step"] == 3 and top["Cijk_gemm"]["us_per_step"] == 30
    seq = (tmp_path / "out" / "seq_de_4_EXTEND.tsv").read_text().splitlines()
    assert seq[1].split("\t")[6:] == ["aten::mul", "sglang/srt/layers/norm.py(10): forward"]
    assert ext["steps"] == 1


def test_skips_truncated_and_kernel_less_traces(tmp_path):
    pt = tmp_path / "traces" / "round_0"
    pt.mkdir(parents=True)
    good = pt / "200-TP-0.trace.json.gz"
    synthetic(good)
    os.utime(good, (1, 1))
    whole = good.read_bytes()
    (pt / "100-TP-0.trace.json.gz").write_bytes(whole[: len(whole) // 2])
    (pt / "salvaged-TP-0.trace.json").write_text(json.dumps(
        {"traceEvents": [{"ph": "X", "cat": "cpu_op", "name": "aten::mm", "ts": 1, "dur": 1}]}))
    assert D.main(["--trace-dir", str(tmp_path / "traces"), "--out", str(tmp_path / "out")]) == 0
    d = json.loads((tmp_path / "out" / "digest.json").read_text())["groups"]["round_0"]
    assert d["trace"] == str(good) and d["step_kinds"]["DECODE"]["steps"] == 2
    good.unlink()
    assert D.main(["--trace-dir", str(tmp_path / "traces"), "--out", str(tmp_path / "out2")]) == 3


def test_short_name():
    assert D.short_name("_ZN5aiter26cross_device_reduce_1stageIDF16bLi8ELb0EEEvPNS_8R") == "aiter::cross_device_reduce_1stage"
    assert D.short_name("void at::native::reduce_kernel<512, 1>(at::native::ReduceOp<float>)").startswith("at::native::reduce_kernel<512")
    assert D.short_name("_fused_norm_kernel(int, int)") == "_fused_norm_kernel"
    assert D.short_name("_ZN3foo3barEv") == "foo::bar"
    t = time.time()
    for s in ("_ZN0" + "00" * 5000 + "!", "_ZN" + "9" * 10000, "_ZN1a" * 20000, "_ZN99x"):
        assert D.short_name(s).startswith(("_ZN", "a"))
    assert time.time() - t < 1.0  # linear on hostile mangled names


@pytest.mark.skipif(not MUSE_POINTS.is_dir(), reason="muse traces not on this box")
def test_muse_traces_match_parse_profile(tmp_path):
    assert D.main(["--trace-dir", str(MUSE_POINTS), "--out", str(tmp_path)]) == 0
    g = json.loads((tmp_path / "digest.json").read_text())["groups"]
    assert set(g) == {"de_1", "de_2", "pr_16384", "pr_2571"}
    ev = D.load_events(g["de_1"]["trace"])
    steps = [e for e in ev if e.get("cat") == "gpu_user_annotation" and D.STEP_RE.match(e["name"])]
    inside = sum(k["dur"] for k in ev if k.get("ph") == "X" and k.get("cat") in D.KERNEL_CATS
                 and any(s["ts"] <= k["ts"] <= s["ts"] + s["dur"] for s in steps))
    got = sum(s["busy_us_per_step"] * s["steps"] for s in g["de_1"]["step_kinds"].values())
    assert got == pytest.approx(inside, rel=1e-3)
    verify = g["de_1"]["step_kinds"]["VERIFY"]
    assert verify["graph_replayed"] and 55 <= verify["layer_period"]["repeats"] <= 70


def test_live_model_code_names_the_classes_and_files_the_server_runs(tmp_path):
    fwd = "sglang/srt/rocm_muse_spark/model.py(1070): forward"
    ev = [X("python_function", "nn.Module: MuseSpark1xMoE_0", 100, 50, 1, 2), X("python_function", fwd, 100, 49, 1, 2),
          X("python_function", "nn.Module: MuseSpark1xMoE_1", 200, 50, 1, 2), X("python_function", fwd, 201, 40, 1, 2),
          X("python_function", "sglang/srt/models/muse_spark.py(700): _forward_experts", 400, 5, 1, 2),
          X("kernel", "k", 500, 3, 3, 3, stream=7)]
    (tmp_path / "pt").mkdir()
    _dump(tmp_path / "pt" / "x-TP-0-EP-0.trace.json.gz", ev)
    out = tmp_path / "out"
    assert D.main(["--trace-dir", str(tmp_path / "pt"), "--out", str(out)]) == 0
    live = json.loads((out / "digest.json").read_text())["live_model_modules"]
    assert live == {"MuseSpark1xMoE": {"sglang/srt/rocm_muse_spark/model.py": 2}}
    md = (out / "digest.md").read_text()
    assert "## Live model code" in md and "`MuseSpark1xMoE` | `sglang/srt/rocm_muse_spark/model.py`" in md
    assert "models/muse_spark.py" not in md
