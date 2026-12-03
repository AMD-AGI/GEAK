#!/usr/bin/env python3
"""Pure-logic coverage for tools/hip_ep_e2e/bench.py: the model_benchmark output
parser, the A/B gate, and the ABBA run order. The runs themselves are verified on
the gfx1151 box, not here.

    python3 -m pytest tools/hip_ep_e2e/tests/test_bench.py
"""
import argparse
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import bench  # noqa: E402

SAMPLE = os.path.join(HERE, "data", "mb_qwen3_0p6b.txt")


def _sample():
    with open(SAMPLE) as f:
        return f.read()


# -- parser ---------------------------------------------------------------------

def test_parse_sample():
    r = bench.parse_model_benchmark(_sample())
    assert r["ttft_us_p50"] == pytest.approx(17046.1)
    assert r["decode_us_p50"] == pytest.approx(3944.39)
    assert r["prompt_tokens"] == 128
    assert r["gen_tokens"] == 16


def test_parse_truncated_raises():
    text = _sample().split("Token generation:")[0]
    with pytest.raises(ValueError, match="Token generation"):
        bench.parse_model_benchmark(text)


def test_parse_empty_raises():
    with pytest.raises(ValueError):
        bench.parse_model_benchmark("Failed to load library /x/libamdgpu-ep.so\n")


# -- gate -----------------------------------------------------------------------

def _runs(ttft, decode, lens=(1024, 2048)):
    """Two runs per length; `ttft` / `decode` map length -> per-run values (us)."""
    return {L: {"ttft": list(ttft[L]), "decode": list(decode[L])} for L in lens}


BASE = _runs({1024: [2000e3, 2010e3], 2048: [4000e3, 4020e3]},
             {1024: [71.0e3, 71.2e3], 2048: [72.0e3, 72.2e3]})


N = {"ttft": 0.01, "decode": 0.01}


def test_gate_accepts_clear_ttft_win():
    cand = _runs({1024: [1900e3, 1905e3], 2048: [3800e3, 3810e3]},
                 {1024: [71.0e3, 71.2e3], 2048: [72.0e3, 72.2e3]})
    g = bench.gate(BASE, cand, N)
    assert g["accepted"] and g["won"] == ["ttft"]
    assert g["per_len"][1024]["ttft_gain"] == pytest.approx(1 - 1902.5 / 2005)
    assert g["per_len"][2048]["decode_held"]


def test_gate_accepts_clear_decode_win():
    cand = _runs({1024: [2000e3, 2010e3], 2048: [4000e3, 4020e3]},
                 {1024: [68.0e3, 68.2e3], 2048: [69.0e3, 69.2e3]})
    g = bench.gate(BASE, cand, N)
    assert g["accepted"] and g["won"] == ["decode"]


def test_gate_rejects_gain_inside_noise():
    cand = _runs({1024: [1995e3, 2000e3], 2048: [3980e3, 4000e3]},
                 {1024: [71.0e3, 71.2e3], 2048: [72.0e3, 72.2e3]})
    g = bench.gate(BASE, cand, N)
    assert not g["accepted"]
    assert not g["per_len"][1024]["ttft_win"]


def test_gate_rejects_decode_regression():
    cand = _runs({1024: [1800e3, 1800e3], 2048: [3600e3, 3600e3]},
                 {1024: [72.6e3, 72.6e3], 2048: [72.0e3, 72.2e3]})
    g = bench.gate(BASE, cand, N)
    assert not g["accepted"]
    assert g["per_len"][1024]["ttft_win"]
    assert not g["per_len"][1024]["decode_held"]


def test_gate_rejects_ttft_regression_behind_a_decode_win():
    cand = _runs({1024: [2100e3, 2100e3], 2048: [4000e3, 4020e3]},
                 {1024: [68.0e3, 68.2e3], 2048: [69.0e3, 69.2e3]})
    g = bench.gate(BASE, cand, N)
    assert not g["accepted"]
    assert not g["per_len"][1024]["ttft_held"]


def test_gate_uses_each_metrics_own_band():
    cand = _runs({1024: [1900e3, 1905e3], 2048: [3800e3, 3810e3]},
                 {1024: [72.0e3, 72.2e3], 2048: [73.0e3, 73.2e3]})
    assert not bench.gate(BASE, cand, N)["accepted"]
    assert bench.gate(BASE, cand, {"ttft": 0.01, "decode": 0.02})["accepted"]
    # a 1.5% decode win is outside a 1% band but inside a 2% one
    cand = _runs({1024: [2000e3, 2010e3], 2048: [4000e3, 4020e3]},
                 {1024: [69.9e3, 70.1e3], 2048: [70.9e3, 71.1e3]})
    assert bench.gate(BASE, cand, N)["accepted"]
    assert not bench.gate(BASE, cand, {"ttft": 0.01, "decode": 0.02})["accepted"]


def test_gate_needs_every_length():
    cand = _runs({1024: [1800e3, 1800e3], 2048: [4000e3, 4020e3]},
                 {1024: [71.0e3, 71.2e3], 2048: [72.0e3, 72.2e3]})
    assert not bench.gate(BASE, cand, N)["accepted"]


def test_gate_missing_length_raises():
    cand = {1024: BASE[1024]}
    with pytest.raises(KeyError):
        bench.gate(BASE, cand, N)


def test_noise_band_is_per_metric_with_a_one_percent_floor():
    aa = {"per_len": {1024: {"ttft_gain": 0.002, "decode_delta": 0.001},
                      2048: {"ttft_gain": -0.004, "decode_delta": -0.003}}}
    assert bench.noise_band(aa) == pytest.approx({"ttft": 0.01, "decode": 0.01})
    aa["per_len"][2048]["ttft_gain"] = -0.017
    aa["per_len"][1024]["decode_delta"] = 0.012
    assert bench.noise_band(aa) == pytest.approx({"ttft": 0.017, "decode": 0.012})


# -- run order ------------------------------------------------------------------

def test_abba_order():
    assert bench.run_order(2) == [("a", "b"), ("b", "a")]
    assert bench.run_order(3) == [("a", "b"), ("b", "a"), ("a", "b")]


# -- command line -----------------------------------------------------------------

def test_lengths_and_counts_must_be_positive():
    assert bench._lens("1024,2048") == [1024, 2048]
    for bad in ("", ",", "0,1024"):
        with pytest.raises(argparse.ArgumentTypeError):
            bench._lens(bad)
    with pytest.raises(argparse.ArgumentTypeError):
        bench._positive("0")


def test_counts_are_checked_on_the_command_line(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["bench.py", "ab", "--model", "m", "--base", "a", "--cand", "b",
                                      "--out", "/tmp/x", "--reps", "0"])
    with pytest.raises(SystemExit) as e:
        bench.main()
    assert e.value.code == 2


def _fake_run(tmp_path, monkeypatch, script):
    exe = tmp_path / "model_benchmark"
    exe.write_text("#!/bin/bash\n" + script)
    exe.chmod(0o755)
    env = bench.hipep_env.Env(pkg=str(tmp_path), therock="/tr", sysroot="/s")
    monkeypatch.setenv("SERVING_GPU_LOCK", str(tmp_path / "gpu.lock"))
    monkeypatch.setattr(bench.hipep_env, "pkg_argv", lambda e, x, args=(): [str(exe), *args])
    monkeypatch.setattr(bench, "prompt_file", lambda model, length, out: "/dev/null")
    (tmp_path / "lib").mkdir(exist_ok=True)
    return env


def test_a_failed_run_raises(tmp_path, monkeypatch):
    env = _fake_run(tmp_path, monkeypatch, "echo boom; exit 7\n")
    with pytest.raises(RuntimeError, match="exited 7"):
        bench.run_once(env, "m", 1024, 4, 1, str(tmp_path / "r.log"))


def test_a_run_of_the_wrong_length_raises(tmp_path, monkeypatch):
    env = _fake_run(tmp_path, monkeypatch, f"cat {SAMPLE}\n")
    with pytest.raises(RuntimeError, match="prompt has 128 tokens, expected about 1024"):
        bench.run_once(env, "m", 1024, 16, 1, str(tmp_path / "r.log"))
    assert bench.run_once(env, "m", 128, 16, 1, str(tmp_path / "r.log"))["ttft_us_p50"] > 0


def test_the_band_comes_from_the_aa_file(tmp_path, monkeypatch):
    cand = _runs({1024: [1975e3, 1975e3], 2048: [3950e3, 3950e3]},  # 1.5% faster TTFT
                 {1024: [71.0e3, 71.2e3], 2048: [72.0e3, 72.2e3]})
    aa = tmp_path / "aa.json"
    aa.write_text(json.dumps({"is_aa": True,
                              "gate": {"per_len": {"1024": {"ttft_gain": -0.02, "decode_delta": 0.0}}}}))
    monkeypatch.setattr(bench.hipep_env.Env, "from_environ",
                        staticmethod(lambda pkg=None: bench.hipep_env.Env(pkg, "/tr", "/s")))
    monkeypatch.setattr(bench.hipep_env, "pkg_info", lambda pkg: {"pkg": pkg})
    monkeypatch.setattr(bench, "collect", lambda *a: {"a": BASE, "b": cand})
    for extra, accepted in (([], True), (["--noise-from", str(aa)], False)):
        monkeypatch.setattr(sys, "argv", ["bench.py", "ab", "--model", "m", "--base", "a", "--cand", "b",
                                          "--out", str(tmp_path / "ab"), *extra])
        bench.main()
        res = json.loads((tmp_path / "ab" / "ab.json").read_text())
        assert res["gate"]["accepted"] is accepted
        assert res["band"]["ttft"] == pytest.approx(0.0149, abs=1e-3), "the band these deltas would set as an A/A"

# -- canonical row (the serving-adapter form) -----------------------------------

def test_canonical_row_is_the_dispatcher_contract():
    row = bench.canonical_row(bench.parse_model_benchmark(_sample()), 1024, 128)
    assert set(("output_throughput", "median_ttft_ms", "median_tpot_ms")) <= set(row)
    assert row["median_ttft_ms"] == pytest.approx(17.0461)
    assert row["median_tpot_ms"] == pytest.approx(3.94439)
    # A single stream's output throughput is the reciprocal of its per-token decode time.
    assert row["output_throughput"] == pytest.approx(1e3 / 3.94439)
    # The header's own token counts win over what the caller asked for.
    assert (row["isl"], row["osl"]) == (128, 16)


# -- the band has a ceiling, not just a floor -----------------------------------

def test_a_noisy_aa_refuses_before_it_measures(tmp_path, monkeypatch):
    """The point of the ceiling is machine time: a lane that runs against a band nothing can clear
    spends hours to learn what the A/A already said."""
    aa = tmp_path / "aa.json"
    aa.write_text(json.dumps({"is_aa": True,
                              "gate": {"per_len": {"1024": {"ttft_gain": -0.225, "decode_delta": 0.0}}}}))
    collected = []
    monkeypatch.setattr(bench.hipep_env.Env, "from_environ",
                        staticmethod(lambda pkg=None: bench.hipep_env.Env(pkg, "/tr", "/s")))
    monkeypatch.setattr(bench, "collect", lambda *a: collected.append(a) or {"a": BASE, "b": BASE})
    monkeypatch.setattr(sys, "argv", ["bench.py", "ab", "--model", "m", "--base", "a", "--cand", "b",
                                      "--out", str(tmp_path / "ab"), "--noise-from", str(aa)])
    with pytest.raises(SystemExit) as e:
        bench.main()
    assert "22.50%" in str(e.value) and "5% ceiling" in str(e.value)
    assert collected == [], "it must refuse before running a single measurement"


def test_a_noisy_box_stops_the_run_measured_here_or_handed_back(tmp_path, monkeypatch):
    """One rule, both ways in: a band above the ceiling means no verdict measured now can mean
    anything. It must hold without a flag (the A/A judges itself, since an A/A IS the band
    measurement) and when an earlier A/A is handed back, where the point is machine time — a lane
    run against a band nothing can clear spends hours to learn what the A/A already said."""
    monkeypatch.setattr(bench.hipep_env.Env, "from_environ",
                        staticmethod(lambda pkg=None: bench.hipep_env.Env(pkg, "/tr", "/s")))
    assert bench.too_noisy({"ttft": bench.MAX_BAND, "decode": 0.0}) == [], "the ceiling itself is measurable"

    # measured here: the caller says this run is the A/A. It cannot be inferred — the A/A this
    # work prescribes is the release against its own REBUILD, and a rebuild is not byte-identical
    # to the shipped library (086945bb vs 41f5183e on gfx1151).
    monkeypatch.setattr(bench.hipep_env, "pkg_info",
                        lambda pkg: {"pkg": pkg, "kernel_lib_md5": "shipped" if pkg == "p" else "rebuilt"})
    noisy = _runs({1024: [2000e3, 2000e3], 2048: [4000e3, 4000e3]},
                  {1024: [71.0e3, 71.0e3], 2048: [72.0e3, 72.0e3]})
    quiet = _runs({1024: [2450e3, 2450e3], 2048: [4000e3, 4000e3]},  # 22.5% apart at 1024
                  {1024: [71.0e3, 71.0e3], 2048: [72.0e3, 72.0e3]})
    monkeypatch.setattr(bench, "collect", lambda *a: {"a": noisy, "b": quiet})
    out = tmp_path / "aa"
    monkeypatch.setattr(sys, "argv", ["bench.py", "ab", "--aa", "--model", "m", "--base", "p",
                                      "--cand", "q", "--out", str(out)])
    with pytest.raises(SystemExit) as e:
        bench.main()
    assert "22.50%" in str(e.value) and "5% ceiling" in str(e.value)
    # and it wrote the evidence, so the next reader sees the band and the verdict
    written = json.loads((out / "ab.json").read_text())
    assert written["too_noisy"] == ["ttft"] and written["is_aa"] is True

    # handed back: refuse before spending a single measurement
    aa = tmp_path / "aa.json"
    aa.write_text(json.dumps({"is_aa": True,
                              "gate": {"per_len": {"1024": {"ttft_gain": -0.225, "decode_delta": 0.0}}}}))
    collected = []
    monkeypatch.setattr(bench, "collect", lambda *a: collected.append(a) or {"a": BASE, "b": BASE})
    monkeypatch.setattr(sys, "argv", ["bench.py", "ab", "--model", "m", "--base", "a", "--cand", "b",
                                      "--out", str(tmp_path / "ab"), "--noise-from", str(aa)])
    with pytest.raises(SystemExit) as e:
        bench.main()
    assert "22.50%" in str(e.value) and "5% ceiling" in str(e.value)
    assert collected == [], "it must refuse before running a single measurement"


def test_an_ab_is_never_a_band(tmp_path, monkeypatch):
    """Two different packages differing by 22.5% is a result, not noise. Without --aa the run does
    not judge itself against the ceiling, and the file it writes must not be accepted as the band —
    grading a candidate against a real difference would hide exactly what the gate is for."""
    monkeypatch.setattr(bench.hipep_env.Env, "from_environ",
                        staticmethod(lambda pkg=None: bench.hipep_env.Env(pkg, "/tr", "/s")))
    monkeypatch.setattr(bench.hipep_env, "pkg_info",
                        lambda pkg: {"pkg": pkg, "kernel_lib_md5": "a" if pkg == "p" else "b"})
    base = _runs({1024: [2450e3, 2450e3], 2048: [4000e3, 4000e3]},
                 {1024: [71.0e3, 71.0e3], 2048: [72.0e3, 72.0e3]})
    cand = _runs({1024: [2000e3, 2000e3], 2048: [4000e3, 4000e3]},
                 {1024: [71.0e3, 71.0e3], 2048: [72.0e3, 72.0e3]})
    monkeypatch.setattr(bench, "collect", lambda *a: {"a": base, "b": cand})
    out = tmp_path / "ab"
    monkeypatch.setattr(sys, "argv", ["bench.py", "ab", "--model", "m", "--base", "p", "--cand", "q",
                                      "--out", str(out)])  # no --aa: this is a candidate A/B
    bench.main()
    written = json.loads((out / "ab.json").read_text())
    assert written["too_noisy"] == [] and written["is_aa"] is False

    monkeypatch.setattr(sys, "argv", ["bench.py", "ab", "--model", "m", "--base", "a", "--cand", "b",
                                      "--out", str(tmp_path / "x"), "--noise-from", str(out / "ab.json")])
    with pytest.raises(SystemExit) as e:
        bench.main()
    assert "was not run with --aa" in str(e.value)


def test_the_verdict_records_which_band_it_used(tmp_path, monkeypatch):
    """A band of 1% can mean 'this box was measured and is quiet' or 'nobody measured'. The
    verdict has to say which, or a reader cannot tell a graded result from a defaulted one."""
    monkeypatch.setattr(bench.hipep_env.Env, "from_environ",
                        staticmethod(lambda pkg=None: bench.hipep_env.Env(pkg, "/tr", "/s")))
    monkeypatch.setattr(bench.hipep_env, "pkg_info",
                        lambda pkg: {"pkg": pkg, "kernel_lib_md5": "a" if pkg == "p" else "b"})
    monkeypatch.setattr(bench, "collect", lambda *a: {"a": BASE, "b": BASE})
    aa = tmp_path / "aa.json"
    aa.write_text(json.dumps({"is_aa": True,
                              "gate": {"per_len": {"1024": {"ttft_gain": -0.02, "decode_delta": 0.0}}},
                              "band": {"ttft": 0.02, "decode": 0.01}}))
    for extra, source in (([], "default"), (["--noise-from", str(aa)], "measured")):
        out = tmp_path / f"ab_{source}"
        monkeypatch.setattr(sys, "argv", ["bench.py", "ab", "--model", "m", "--base", "p",
                                          "--cand", "q", "--out", str(out), *extra])
        bench.main()
        assert json.loads((out / "ab.json").read_text())["noise_source"] == source
