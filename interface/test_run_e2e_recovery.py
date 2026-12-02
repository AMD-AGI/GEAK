#!/usr/bin/env python3
"""Tests for run_e2e's guaranteed interface-file emission + intermediate-win
recovery.

CONTRACT under test: as long as GEAK produced ANY measured E2E effect on
disk, result.json (+ kernel_journey.json) MUST be written — no termination,
timeout, signal, or exception may leave the interface files missing.

Run: python3 -m pytest GEAK/interface/test_run_e2e_recovery.py -v
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import signal
import subprocess
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent


def _load():
    spec = importlib.util.spec_from_file_location("run_e2e", _HERE / "run_e2e.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rx = _load()


@pytest.fixture(autouse=True)
def _gpu_identity(monkeypatch):
    monkeypatch.setenv(
        "GEAK_GPU_IDENTITY_JSON",
        json.dumps({
            "gfx": "gfx950",
            "target": "unknown",
            "marketing_name": "AMD Instinct MI355X",
            "physical_cu_count": 256,
        }),
    )


def _make_eval_dir(tmp_path: Path, *, accepted: bool = True,
                   with_validation: bool = False) -> Path:
    """Build a fake eval_dir with a bench_e2e.sh + an accepted intermediate."""
    eval_dir = tmp_path / "e2e_fake"
    (eval_dir / "overlay" / "cand_fused_moe_kernel_gptq_awq").mkdir(parents=True)
    (eval_dir / "bench_e2e.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    ir = {
        "short_name": "fused_moe_kernel_gptq_awq",
        "winner_kind": "env",
        "apply_env": "VLLM_TUNED_CONFIG_FOLDER=/x/config/integrate_moe_tuned",
        "apply_flags": "--max-num-batched-tokens 16384",
        "isolated_speedup": 1.5902,
        "ref_med": 461.314, "cand_med": 535.352,
        "e2e_throughput_tok_s": 535.352, "e2e_delta_pct": 16.049,
        "output_parity": "pass",
        "gate": "accepted" if accepted else "rejected",
        "serving_config": {"backend": "vllm", "tp": 8, "gpu": "0,1,2,3,4,5,6,7"},
    }
    (eval_dir / "overlay" / "cand_fused_moe_kernel_gptq_awq"
     / "integrate_result.json").write_text(json.dumps(ir), encoding="utf-8")
    if with_validation:
        (eval_dir / "director_e2e_validation.json").write_text(json.dumps({
            "baseline_throughput_tok_s": 461.314,
            "director_verified_throughput_tok_s": 535.352,
            "throughput_speedup": 1.16, "output_parity": "pass",
            "serving_config": {"final_flags": "--max-num-batched-tokens 16384"},
        }), encoding="utf-8")
    return eval_dir


def _handoff(eval_dir: Path) -> dict:
    return {
        "schema_version": 2, "model_path": "/models/fake", "framework": "vllm",
        "tp": 8, "workload": {"isl": 8192, "osl": 1024, "conc": 64},
        "exp_root": str(eval_dir.parent), "eval_dir": str(eval_dir),
    }


def test_kb_recovery_persists_metadata_on_the_actual_writer_input(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_CLIENT", "agentx")
    eval_dir = _make_eval_dir(tmp_path)
    h = _handoff(eval_dir)
    h["workload_spec"] = {"kind": "agentx_trace_replay", "corpus": "trace_a", "duration_s": 3600}
    wf = {"eval_dir": str(eval_dir), "baseline_throughput_tok_s": 100,
          "final_throughput_tok_s": 110, "metric_basis": "p90_intvty_inferencex",
          "workload": {"isl": 89000, "osl": 900, "shape_provenance": "agentx_measured_this_run"}}
    result = rx.normalize_result(h, wf)
    enriched = rx._enrich_kb_return(wf, result)
    rx._persist_workflow_return(eval_dir, enriched)
    stored = json.loads((eval_dir / rx.WORKFLOW_RETURN_FILE).read_text())
    assert stored["comparability"]["geak_workload_kind"] == "agentx_trace_replay"
    assert stored["workload"]["corpus"] == "trace_a"
    assert stored["workload"]["isl"] == 89000
    assert stored["metric_basis"] == "p90_intvty_inferencex"


def test_kb_recovery_uses_measured_shape_when_the_return_has_no_workload(tmp_path):
    eval_dir = _make_eval_dir(tmp_path)
    (eval_dir / "baseline").mkdir()
    (eval_dir / "baseline" / "bench_summary.json").write_text(json.dumps(
        {"observed_isl": 89000, "observed_osl": 900}))
    h = _handoff(eval_dir)
    h["workload_spec"] = {"kind": "agentx_trace_replay", "corpus": "trace_a"}
    wf = {"eval_dir": str(eval_dir), "baseline_throughput_tok_s": 100,
          "final_throughput_tok_s": 110}
    stored = rx._enrich_kb_return(wf, rx.normalize_result(h, wf))
    assert stored["workload"]["isl"] == 89000
    assert stored["workload"]["shape_provenance"] == "agentx_measured_this_run"


# ── intermediate-win recovery ───────────────────────────────────────────────

def test_recover_best_intermediate_win_config(tmp_path):
    eval_dir = _make_eval_dir(tmp_path, accepted=True)
    wf = rx._recover_best_intermediate_win(eval_dir)
    assert wf is not None
    assert wf["recovered_intermediate"] is True
    assert wf["final_throughput_tok_s"] == pytest.approx(535.352)
    assert wf["throughput_speedup"] == pytest.approx(535.352 / 461.314)
    assert wf["accepted_config"]["flags"] == "--max-num-batched-tokens 16384"
    assert "VLLM_TUNED_CONFIG_FOLDER" in wf["accepted_config"]["env"]
    # winner_kind == "env" => config-only, not an authored kernel.
    assert wf["accepted_kernels"] == []


def test_recover_skips_rejected(tmp_path):
    eval_dir = _make_eval_dir(tmp_path, accepted=False)
    assert rx._recover_best_intermediate_win(eval_dir) is None


def test_recover_intermediate_nested_schema(tmp_path):
    """The Kimi-K2.6 20260621T151617Z shape: a real accepted win whose numbers are
    NESTED under e2e/accepted_config (not flat). Must still recover (+14.74%)."""
    eval_dir = tmp_path / "e2e_nested"
    (eval_dir / "overlay" / "cand_int4_fused_moe_grouped_gemm").mkdir(parents=True)
    (eval_dir / "bench_e2e.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    ir = {
        "short_name": "int4_fused_moe_grouped_gemm",
        "winner_kind": "env", "isolated_speedup": 1.631, "pct_gpu_time": 50,
        "gate": "accepted", "output_parity": "pass",
        "e2e": {
            "ref_median_tok_s": 504.189, "cand_median_tok_s": 578.502,
            "ref_max_tok_s": 504.426, "cand_min_tok_s": 578.033,
            "delta_pct": 14.739, "non_overlapping": True,
            "ttft_ms_ref": 3294.168, "ttft_ms_cand": 5131.849,
            "tpot_ms_ref": 121.448, "tpot_ms_cand": 103.456,
        },
        "accepted_config": {
            "apply_env": "VLLM_TUNED_CONFIG_FOLDER=/x/config/moe_tuned",
            "apply_flags": "--max-num-batched-tokens 16384",
        },
    }
    (eval_dir / "overlay" / "cand_int4_fused_moe_grouped_gemm"
     / "integrate_result.json").write_text(json.dumps(ir), encoding="utf-8")
    wf = rx._recover_best_intermediate_win(eval_dir)
    assert wf is not None, "nested-schema accepted win must NOT be skipped"
    assert wf["baseline_throughput_tok_s"] == pytest.approx(504.189)
    assert wf["final_throughput_tok_s"] == pytest.approx(578.502)
    assert wf["throughput_speedup"] == pytest.approx(578.502 / 504.189)
    assert wf["accepted_config"]["flags"] == "--max-num-batched-tokens 16384"
    assert "VLLM_TUNED_CONFIG_FOLDER" in wf["accepted_config"]["env"]
    out = rx.normalize_result(_handoff(eval_dir), wf)
    assert out["status"] == "ok"
    assert out["result_source"] == "disk_intermediate_win"
    # Latency is carried from the candidate (accepted) A/B leg, not fabricated.
    assert out["ttft_ms"] == pytest.approx(5131.849)
    assert out["tpot_ms"] == pytest.approx(103.456)


# ── which intermediate becomes the headline ─────────────────────────────────
# Salvaging a win means choosing one candidate out of a pool and calling its
# number the run's result. The pool is small and noisy, so the choice itself can
# manufacture a gain: taking a maximum over N preferentially selects whichever
# candidate drew the most favourable reference leg. These tests pin the rules
# that keep the choice honest — the same rules e2e_workflow.js applies when it
# banks a candidate live.

def _candidate(eval_dir: Path, name: str, **fields) -> Path:
    """One integrate A/B on disk. Defaults describe a clean, believable win."""
    cand_dir = eval_dir / "overlay" / f"cand_{name}"
    cand_dir.mkdir(parents=True, exist_ok=True)
    (cand_dir / "_overlay_manifest.json").write_text("{}", encoding="utf-8")
    ir = {
        "short_name": name,
        "gate": "accepted",
        "output_parity": "pass",
        "parity_kind": "byte_exact",
        "ab_complete": True,
        "ref_med": 1000.0,
        "cand_med": 1100.0,
        "e2e_throughput_tok_s": 1100.0,
        "e2e_delta_pct": 10.0,
    }
    ir.update(fields)
    (cand_dir / "integrate_result.json").write_text(json.dumps(ir), encoding="utf-8")
    return cand_dir


def test_the_candidate_with_the_larger_delta_wins_not_the_faster_one(tmp_path):
    """Each candidate was measured against its own reference leg at its own point
    in the session, so absolute throughputs are not comparable across them.
    Ranking by throughput picks whichever one drew the slowest reference."""
    eval_dir = tmp_path / "e2e_rank"
    _candidate(eval_dir, "real_win", ref_med=1000.0, cand_med=1100.0,
               e2e_throughput_tok_s=1100.0, e2e_delta_pct=10.0)
    _candidate(eval_dir, "lucky_ref", ref_med=1190.0, cand_med=1200.0,
               e2e_throughput_tok_s=1200.0, e2e_delta_pct=0.84)

    wf = rx._recover_best_intermediate_win(eval_dir)

    assert wf["accepted_kernels"][0]["short_name"] == "real_win"
    assert wf["throughput_speedup"] == pytest.approx(1.1)
    assert wf["baseline_throughput_tok_s"] == pytest.approx(1000.0)
    assert wf["final_throughput_tok_s"] == pytest.approx(1100.0)


def test_an_accepted_candidate_outranks_a_stacked_one(tmp_path):
    """'stack' means non-negative and worth compounding, NOT a standalone win —
    so it never displaces a candidate the integrator actually accepted."""
    eval_dir = tmp_path / "e2e_gate"
    _candidate(eval_dir, "accepted_win", gate="accepted", e2e_delta_pct=2.0,
               ref_med=1000.0, cand_med=1020.0, e2e_throughput_tok_s=1020.0)
    _candidate(eval_dir, "stacked", gate="stack", e2e_delta_pct=9.0,
               ref_med=1000.0, cand_med=1090.0, e2e_throughput_tok_s=1090.0)

    wf = rx._recover_best_intermediate_win(eval_dir)

    assert wf["throughput_speedup"] == pytest.approx(1.02)
    assert wf["recovery_evidence"]["selected"] == "accepted_win"
    assert wf["recovery_evidence"]["selected_gate"] == "accepted"
    assert wf.get("recovered_stack_provisional") is None


def test_a_stack_only_salvage_is_reported_as_provisional(tmp_path):
    """Nothing cleared the integrator's bar for a standalone win and no Director
    ever arbitrated the combination, so the number ships labelled as such rather
    than as a clean win."""
    eval_dir = tmp_path / "e2e_stack_only"
    _candidate(eval_dir, "gemm1", gate="stack", e2e_delta_pct=1.95,
               ref_med=9216.263, cand_med=9395.961, e2e_throughput_tok_s=9395.961)
    _candidate(eval_dir, "gemm2", gate="stack", e2e_delta_pct=0.358,
               ref_med=9349.13, cand_med=9382.56, e2e_throughput_tok_s=9382.56)

    wf = rx._recover_best_intermediate_win(eval_dir)
    assert wf["recovered_stack_provisional"] is True
    assert wf["recovery_evidence"]["stack_only"] is True

    out = rx.normalize_result(_handoff(eval_dir), wf)
    assert out["result_source"] == "disk_stack_provisional"
    assert out["validation_evidence"]["recovery"]["selected"] == "gemm1"


def test_a_surprising_speedup_without_confirmation_stays_pending_on_recovery(tmp_path):
    """Recovery cannot run the independent review; it must preserve a pending win
    rather than bypass the live review or classify it as incorrect output."""
    eval_dir = tmp_path / "e2e_implausible"
    # 25.5% GPU time at 1.02x isolated caps the e2e gain at ~0.50%.
    _candidate(eval_dir, "corrupt", parity_kind="accuracy", pct_gpu_time=25.5,
               isolated_speedup=1.02, e2e_delta_pct=1.95,
               ref_med=9216.263, cand_med=9395.961, e2e_throughput_tok_s=9395.961)

    assert rx._recover_best_intermediate_win(eval_dir) is None
    record = rx._integrate_candidates(eval_dir)[0]
    assert record["speedup_review_pending"] is True
    assert record["output_parity"] == "pass"


def _measurement(name, **extra):
    return {
        "measurement_id": name, "candidate_digest": "candidate-content",
        "reference_digest": "h0-content", "workload_digest": "workload",
        "ref_summary": f"/bench/{name}/ref.json", "cand_summary": f"/bench/{name}/cand.json",
        "ref_replicas": 2, "cand_replicas": 2, "fresh_pair": True,
        "configs_matched": True, "workload_matched": True, **extra,
    }


def _issue522_candidate(eval_dir, **extra):
    return _candidate(eval_dir, "h1", **{
        "parity_kind": "accuracy", "pct_gpu_time": 7.18, "isolated_speedup": 1.4596,
        "e2e_delta_pct": 7.72, "ref_med": 335.171, "cand_med": 361.051,
        "e2e_throughput_tok_s": 361.051, "measurement_evidence": _measurement("original"), **extra,
    })


def test_issue522_recovery_uses_full_module_coverage(tmp_path):
    eval_dir = tmp_path / "e2e_coverage"
    _issue522_candidate(eval_dir, affected_gpu_time={
        "candidate_digest": "candidate-content",
        "profile_path": "/profile/h0.json", "reference_digest": "h0-content", "workload_digest": "workload",
        "kernels": [{"id": name, "pct_gpu_time": pct} for name, pct in
                    (("decode_in", 7.18), ("decode_out", 3.47), ("prefill", 1.37))],
    })
    wf = rx._recover_best_intermediate_win(eval_dir)
    assert wf["final_throughput_tok_s"] == pytest.approx(361.051)
    estimate = wf["recovery_evidence"]["speedup_estimate"]
    assert estimate["pct_gpu_time"] == pytest.approx(12.02)
    assert estimate["estimate_pct"] == pytest.approx(3.9337544649)
    assert estimate["source"] == "coverage_uniform_estimate"


def test_profile_and_measurement_share_workload_identity_digest():
    # #524 feedback: a different bench protocol must not hide coverage of the same workload.
    ir = {"pct_gpu_time": 6.49, "isolated_speedup": 1.7746,
          "measurement_evidence": _measurement("original", protocol_digest="inferencex-warm-40x8"),
          "affected_gpu_time": {
              "candidate_digest": "candidate-content",
              "profile_path": "/profile/h0.json", "reference_digest": "h0-content", "workload_digest": "workload",
              "kernels": [{"id": name, "pct_gpu_time": pct} for name, pct in
                          (("e01", 6.49), ("router_gemv", 2.84), ("sort", 2.84))],
          }}
    estimate = rx._speedup_estimate(ir)
    assert estimate["source"] == "coverage_uniform_estimate"
    assert estimate["pct_gpu_time"] == pytest.approx(12.17)
    assert estimate["estimate_pct"] == pytest.approx(5.61, abs=0.01)
    assert not rx._speedup_needs_review(ir, 6.2, estimate["estimate_pct"])


def test_per_path_coverage_counts_removed_reduce_once(tmp_path):
    rows = [{"id": "gemm", "pct_gpu_time": 7.18, "isolated_speedup": 1.28},
            {"id": "reduce", "pct_gpu_time": 2.65, "removed": True},
            {"id": "prefill", "pct_gpu_time": 1.37, "isolated_speedup": 1.94}]
    ir = {"pct_gpu_time": 7.18, "isolated_speedup": 1.4596,
          "measurement_evidence": _measurement("original"), "affected_gpu_time": {
              "candidate_digest": "candidate-content",
              "profile_path": "/profile/h0.json", "reference_digest": "h0-content", "workload_digest": "workload",
              "kernels": rows + [dict(rows[1])],
          }}
    estimate = rx._speedup_estimate(ir)
    saved = .0718 * (1 - 1 / 1.28) + .0265 + .0137 * (1 - 1 / 1.94)
    assert estimate["estimate_pct"] == pytest.approx((1 / (1 - saved) - 1) * 100)
    assert estimate["source"] == "coverage_per_path"
    ir["affected_gpu_time"]["reference_digest"] = "pre-h0"
    assert rx._speedup_estimate(ir)["source"] == "head_estimate"
    ir["affected_gpu_time"]["reference_digest"] = "h0-content"
    ir["affected_gpu_time"]["kernels"][-1]["pct_gpu_time"] = 3
    assert rx._speedup_estimate(ir)["source"] == "head_estimate"


def test_confirmed_speedup_is_recovered_above_the_head_estimate(tmp_path):
    eval_dir = tmp_path / "e2e_confirmed"
    _issue522_candidate(eval_dir, measurement_evidence=_measurement("confirmation"),
                        speedup_review={"status": "confirmed", "original_measurement": _measurement("original")})
    wf = rx._recover_best_intermediate_win(eval_dir)
    assert wf["final_throughput_tok_s"] == pytest.approx(361.051)
    assert wf["recovery_evidence"]["awaiting_speedup_review"] is None


@pytest.mark.parametrize("changed", [
    {"candidate_digest": "new-patch"}, {"reference_digest": "new-stack"}, {"workload_digest": "new-workload"},
    {"protocol_digest": "different-bench-protocol"}, {"measurement_id": "original"}, {"ref_summary": "/bench/original/ref.json"},
    {"ref_replicas": 1}, {"cand_replicas": 1}, {"ref_replicas": "2"}, {"cand_replicas": 2.5},
    {"fresh_pair": False}, {"configs_matched": False}, {"workload_matched": False},
])
def test_recovery_cannot_confirm_changed_or_cached_evidence(tmp_path, changed):
    eval_dir = tmp_path / "e2e_unconfirmed"
    _issue522_candidate(eval_dir, measurement_evidence=_measurement("confirmation", **changed),
                        speedup_review={"status": "confirmed", "original_measurement": _measurement("original")})
    assert rx._recover_best_intermediate_win(eval_dir) is None


@pytest.mark.parametrize("status,measurement_id,recover", [
    ("confirmed", "original", True), ("inconclusive", "original", False),
    ("rejected", "original", False), ("confirmed", "other-candidate", False),
])
def test_recovery_reads_workflow_review_checkpoint_only_for_the_same_measurement(tmp_path, status, measurement_id, recover):
    eval_dir = tmp_path / "e2e_review_checkpoint"
    cand = _issue522_candidate(eval_dir)
    raw = json.loads((cand / "integrate_result.json").read_text())
    reviewed = {**raw, "measurement_evidence": _measurement("confirmation"),
                "speedup_review": {"status": status, "original_measurement": _measurement(measurement_id)}}
    checkpoint = eval_dir / "overlay" / "candidate_h1" / "e2e_validation.json"
    checkpoint.parent.mkdir()
    checkpoint.write_text(json.dumps({"integration_result": reviewed}))
    wf = rx._recover_best_intermediate_win(eval_dir)
    assert (wf is not None) is recover
    if recover:
        assert wf["final_throughput_tok_s"] == pytest.approx(361.051)


def test_an_integrator_pending_flag_does_not_block_a_gain_within_the_coverage_estimate(tmp_path):
    eval_dir = tmp_path / "e2e_flagged_within_estimate"
    _candidate(eval_dir, "h1", parity_kind="accuracy", pct_gpu_time=13.6954, isolated_speedup=1.5265,
               e2e_delta_pct=12.79, ref_med=50.467, cand_med=56.921, e2e_throughput_tok_s=56.921,
               measurement_evidence=_measurement("original"),
               affected_gpu_time={
                   "candidate_digest": "candidate-content",
                   "profile_path": "/profile/h0.json", "reference_digest": "h0-content", "workload_digest": "workload",
                   "kernels": [{"id": name, "pct_gpu_time": pct} for name, pct in
                               (("gemm_0", 13.6954), ("gemm_1", 3.2377), ("gate", 2.2092))],
               },
               speedup_review={"status": "pending", "estimate": {"amdahl_e2e_ceiling_pct": 4.96}})
    record = rx._integrate_candidates(eval_dir)[0]
    assert record["speedup_estimate"]["estimate_pct"] == pytest.approx(7.069, abs=0.001)
    assert record["speedup_review_pending"] is False
    wf = rx._recover_best_intermediate_win(eval_dir)
    assert wf["final_throughput_tok_s"] == pytest.approx(56.921)


def test_an_integrator_pending_flag_keeps_a_surprising_gain_awaiting_review(tmp_path):
    eval_dir = tmp_path / "e2e_flagged_surprising"
    _issue522_candidate(eval_dir, speedup_review={"status": "pending"})
    assert rx._recover_best_intermediate_win(eval_dir) is None
    assert rx._integrate_candidates(eval_dir)[0]["speedup_review_pending"] is True


def test_byte_exact_parity_is_trusted_above_its_ceiling(tmp_path):
    """The ceiling comes from an imperfect profile, so a hard correctness
    guarantee outranks it — the guard only applies where parity was waived."""
    eval_dir = tmp_path / "e2e_byte_exact"
    _candidate(eval_dir, "real", parity_kind="byte_exact", pct_gpu_time=5.09,
               isolated_speedup=1.1362, e2e_delta_pct=2.935,
               ref_med=12503.149, cand_med=12870.056,
               e2e_throughput_tok_s=12870.056)

    wf = rx._recover_best_intermediate_win(eval_dir)
    assert wf is not None
    assert wf["recovery_evidence"]["delta_over_amdahl_ceiling"] == pytest.approx(4.78, abs=0.02)


def test_a_parity_failure_is_never_salvaged(tmp_path):
    eval_dir = tmp_path / "e2e_parity"
    _candidate(eval_dir, "broken", output_parity="fail", e2e_delta_pct=12.0)
    assert rx._recover_best_intermediate_win(eval_dir) is None


def test_an_incomplete_ab_is_never_salvaged(tmp_path):
    """Only one leg was measured, so there is no ratio to report."""
    eval_dir = tmp_path / "e2e_incomplete"
    _candidate(eval_dir, "half_measured", ab_complete=False, e2e_delta_pct=12.0)
    assert rx._recover_best_intermediate_win(eval_dir) is None


def test_every_distinct_kernel_in_the_stack_is_credited(tmp_path):
    """The deployed overlay is the whole stack, so reporting one of several
    stacked kernels loses both the attribution and the fact that more than one
    change is live."""
    eval_dir = tmp_path / "e2e_stacked"
    _candidate(eval_dir, "kernel_a", e2e_delta_pct=4.0,
               ref_med=1000.0, cand_med=1040.0, e2e_throughput_tok_s=1040.0)
    _candidate(eval_dir, "kernel_b", gate="stack", e2e_delta_pct=1.0,
               ref_med=1040.0, cand_med=1050.4, e2e_throughput_tok_s=1050.4)

    wf = rx._recover_best_intermediate_win(eval_dir)
    kernels = {k["short_name"]: k for k in wf["accepted_kernels"]}

    assert set(kernels) == {"kernel_a", "kernel_b"}
    assert kernels["kernel_a"]["headline"] is True
    assert kernels["kernel_b"]["headline"] is False
    assert kernels["kernel_b"]["gate"] == "stack"
    assert wf["recovery_evidence"]["distinct_kernels_banked"] == 2


def test_competing_backends_for_one_kernel_are_counted_once(tmp_path):
    """The workflow benches several backends per op and banks at most one, so
    two candidates sharing a short_name are alternatives, not a stack."""
    eval_dir = tmp_path / "e2e_backends"
    _candidate(eval_dir, "mhc_fused", e2e_delta_pct=7.266,
               ref_med=2507.818, cand_med=2690.029, e2e_throughput_tok_s=2690.029)
    triton = eval_dir / "overlay" / "cand_mhc_fused_c1_flydsl"
    triton.mkdir(parents=True)
    (triton / "integrate_result.json").write_text(json.dumps({
        "short_name": "mhc_fused", "gate": "stack", "output_parity": "pass",
        "parity_kind": "byte_exact", "ab_complete": True, "e2e_delta_pct": 1.569,
        "ref_med": 2507.818, "cand_med": 2547.158,
        "e2e_throughput_tok_s": 2547.158,
    }), encoding="utf-8")

    wf = rx._recover_best_intermediate_win(eval_dir)

    assert [k["short_name"] for k in wf["accepted_kernels"]] == ["mhc_fused"]
    assert wf["recovery_evidence"]["candidates_eligible"] == 2
    assert wf["recovery_evidence"]["distinct_kernels_banked"] == 1


def test_config_from_every_banked_candidate_is_carried_forward(tmp_path):
    """A config win banked before a later kernel win is still live on the
    server; dropping it makes every downstream reuse relaunch un-optimized."""
    eval_dir = tmp_path / "e2e_config"
    _candidate(eval_dir, "env_tuning", winner_kind="env", e2e_delta_pct=3.0,
               apply_env="FOO=1", apply_flags="--flag-a",
               ref_med=1000.0, cand_med=1030.0, e2e_throughput_tok_s=1030.0)
    _candidate(eval_dir, "kernel_win", e2e_delta_pct=6.0,
               ref_med=1030.0, cand_med=1091.8, e2e_throughput_tok_s=1091.8)

    wf = rx._recover_best_intermediate_win(eval_dir)

    assert wf["accepted_config"]["env"] == "FOO=1"
    assert wf["accepted_config"]["flags"] == "--flag-a"
    # The config winner is not an authored kernel, so only the kernel is listed.
    assert [k["short_name"] for k in wf["accepted_kernels"]] == ["kernel_win"]


def test_the_stack_throughput_is_not_divided_by_a_local_reference(tmp_path):
    """e2e_throughput_tok_s is the running stack total, carried forward
    unchanged on a reject; ref_med is this candidate's own leg. Dividing one by
    the other describes no A/B that was ever run."""
    eval_dir = tmp_path / "e2e_mixed"
    _candidate(eval_dir, "only_stack_total", gate="stack", e2e_delta_pct=2.0,
               ref_med=12797.505, cand_med=0, e2e_throughput_tok_s=12870.056)

    wf = rx._recover_best_intermediate_win(eval_dir)

    assert wf["throughput_speedup"] == pytest.approx(1.02)
    assert wf["final_throughput_tok_s"] == pytest.approx(12870.056)
    assert wf["baseline_throughput_tok_s"] == pytest.approx(12870.056 / 1.02)


def test_recover_workflow_return_falls_back_to_intermediate(tmp_path):
    eval_dir = _make_eval_dir(tmp_path, accepted=True, with_validation=False)
    wf = rx._recover_workflow_return(eval_dir.parent)
    assert wf is not None and wf.get("recovered_intermediate") is True


def test_recover_workflow_return_prefers_validation(tmp_path):
    eval_dir = _make_eval_dir(tmp_path, accepted=True, with_validation=True)
    wf = rx._recover_workflow_return(eval_dir.parent)
    assert wf is not None
    # The director path does NOT tag recovered_intermediate.
    assert not wf.get("recovered_intermediate")


# ── a trace replay killed mid-Validate ──────────────────────────────────────
# Validate measures a trace replay in canonical-window legs, so a run can be killed
# after validation/base and validation/final finished but before the Director
# returned. Those two legs are the same-session pair of the final stack.
def _validation_leg(eval_dir: Path, leg: str, median: float, **fields) -> Path:
    summary = {
        "metric_basis": "e2e_norm_intvty_p50", "throughput_tok_s_median": median,
        "guard_e2e_norm_intvty_p90_median": 40.0, "guard_aggregate_output_tok_s_median": 160.0,
        "guard_aggregate_total_token_tok_s_median": 22800.0,
        "ttft_ms_median": 450.0, "tpot_ms_median": 6.6,
        "warmup_protocol": "replay_per_lane", "measurement_purpose": "validation",
        "status": "complete", "usable_for_acceptance": True,
    }
    summary.update(fields)
    path = eval_dir / "validation" / leg / "bench_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: v for k, v in summary.items() if v is not None}),
                    encoding="utf-8")
    return path


def _agentx_handoff(eval_dir: Path) -> dict:
    return {**_handoff(eval_dir),
            "workload_spec": {"kind": "agentx_trace_replay", "duration_s": 3600}}


def test_finished_validate_legs_are_the_result_of_a_killed_run(tmp_path, monkeypatch):
    """A Kimi K3.1 run was killed in a repeat pair after the prescribed pair had finished
    at +2.1%, and reported its search A/B instead. The Validate pair is the result now,
    judged by the KEEP rule on those two legs; the stack stays the salvage tier's."""
    monkeypatch.delenv("E2E_METRIC", raising=False)
    eval_dir = _make_eval_dir(tmp_path)
    base = _validation_leg(eval_dir, "base", 122.374)
    final = _validation_leg(eval_dir, "final", 125.0, ttft_ms_median=451.0)
    wf = rx._recover_workflow_return(eval_dir.parent)
    assert wf["validation_status"] == "recovered_validation_legs"
    assert wf["recovered_from_disk"] is True and wf["recovered_intermediate"] is False
    assert wf["accepted_config"]["flags"] == "--max-num-batched-tokens 16384"
    assert wf["recovery_evidence"]["validation_legs"] == [str(base), str(final)]
    assert wf["recovery_evidence"]["salvage_validation_status"] == "recovered_intermediate"

    out = rx.normalize_result(_agentx_handoff(eval_dir), wf)
    assert out["result_source"] == "disk_validation_legs"
    assert out["baseline_throughput_tok_s"] == pytest.approx(122.374)
    assert out["final_throughput_tok_s"] == pytest.approx(125.0)
    assert out["throughput_speedup"] == pytest.approx(125.0 / 122.374)
    assert out["baseline_basis"]["baseline_basis_source"] == "validation_base_bench_summary"
    assert out["ttft_ms"] == pytest.approx(451.0)
    assert out["validation_evidence"]["validation_status"] == "recovered_validation_legs"
    acceptance = out["validation_evidence"]["acceptance"]
    assert acceptance["keep"] is False and acceptance["not_checked"] == []
    assert out["status"] == "no_gain"


def test_validate_legs_that_keep_ship_ok_but_unverified(tmp_path, monkeypatch):
    """No Director arbitrated the pair, so the KB records it without promoting it."""
    monkeypatch.delenv("E2E_METRIC", raising=False)
    eval_dir = _make_eval_dir(tmp_path)
    _validation_leg(eval_dir, "base", 100.0)
    _validation_leg(eval_dir, "final", 110.0)
    wf = rx._recover_workflow_return(eval_dir.parent)
    out = rx.normalize_result(_agentx_handoff(eval_dir), wf)
    assert out["status"] == "ok" and out["throughput_speedup"] == pytest.approx(1.1)
    assert out["validation_evidence"]["acceptance"]["keep"] is True
    seen = _kb_store(monkeypatch)
    rx._kb_write_back(_kb_eval_dir(tmp_path / "kb"), wf, {})
    assert "--no-promote" in seen["cmd"]


@pytest.mark.parametrize("leg, fields", [
    ("final", {"status": "incomplete"}),
    ("final", {"usable_for_acceptance": False}),
    ("base", {"measurement_purpose": "parity"}),
    ("base", {"warmup_protocol": None}),            # a fixed ISL/OSL leg
    ("final", {"metric_basis": "aggregate_output_tok_s"}),
    ("final", {"throughput_tok_s_median": 0}),
])
def test_validate_legs_that_did_not_both_finish_change_nothing(tmp_path, leg, fields):
    eval_dir = _make_eval_dir(tmp_path)
    for name, median in (("base", 100.0), ("final", 110.0)):
        _validation_leg(eval_dir, name, median, **(fields if name == leg else {}))
    wf = rx._recover_workflow_return(eval_dir.parent)
    assert wf["validation_status"] == "recovered_intermediate"
    assert wf["throughput_speedup"] == pytest.approx(535.352 / 461.314)
    assert not wf.get("recovered_validation_legs")


def test_validate_legs_from_before_the_latest_fence_are_stale(tmp_path):
    """A resumed run keeps its eval dir: legs older than the fence its own final phase wrote
    belong to an earlier Validate, not to the stack this run salvaged."""
    eval_dir = _make_eval_dir(tmp_path)
    legs = [_validation_leg(eval_dir, "base", 100.0), _validation_leg(eval_dir, "final", 110.0)]
    fence = eval_dir / rx.FINAL_PHASE_FENCE_FILE
    fence.write_text(json.dumps({"stage": "validate"}), encoding="utf-8")
    os.utime(legs[0], (fence.stat().st_mtime + 60,) * 2)
    os.utime(legs[1], (fence.stat().st_mtime - 60,) * 2)
    assert not rx._recover_workflow_return(eval_dir.parent).get("recovered_validation_legs")
    os.utime(legs[1], (fence.stat().st_mtime + 120,) * 2)
    assert rx._recover_workflow_return(eval_dir.parent)["recovered_validation_legs"] is True


def test_validate_legs_whose_age_cannot_be_read_change_nothing(tmp_path, monkeypatch):
    """A leg it cannot stat leaves the salvage standing instead of failing the recovery."""
    eval_dir = _make_eval_dir(tmp_path)
    _validation_leg(eval_dir, "base", 100.0)
    _validation_leg(eval_dir, "final", 110.0)
    real_stat = Path.stat

    def stat(self, *args, **kwargs):
        if self.name == "bench_summary.json":
            raise PermissionError(str(self))
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)
    assert rx._finished_validation_legs(eval_dir) is None


def test_a_missing_final_leg_changes_nothing(tmp_path):
    eval_dir = _make_eval_dir(tmp_path)
    _validation_leg(eval_dir, "base", 100.0)
    assert rx._recover_workflow_return(eval_dir.parent)["validation_status"] == \
        "recovered_intermediate"


def test_a_director_verdict_outranks_the_validate_legs(tmp_path):
    eval_dir = _make_eval_dir(tmp_path, with_validation=True)
    _validation_leg(eval_dir, "base", 100.0)
    _validation_leg(eval_dir, "final", 90.0)
    wf = rx._recover_workflow_return(eval_dir.parent)
    assert not wf.get("recovered_validation_legs")
    assert wf["final_throughput_tok_s"] == pytest.approx(535.352)


# ── completed-but-no-gain recovery (the Kimi-K2.6 20260621 failure) ──────────
def _make_no_gain_eval_dir(tmp_path: Path) -> Path:
    """Mimic a run that COMPLETED but accepted nothing: a measured baseline,
    a REJECTED head (do-no-harm), validation benches that ran, an empty overlay,
    and NO director_e2e_validation.json. This is the exact shape that used to be
    misreported as workflow_parse_error."""
    eval_dir = tmp_path / "e2e_nogain"
    (eval_dir / "baseline").mkdir(parents=True)
    (eval_dir / "final").mkdir(parents=True)
    (eval_dir / "validation" / "final").mkdir(parents=True)
    (eval_dir / "overlay" / "cand_mla_decode_fwd").mkdir(parents=True)
    (eval_dir / "bench_e2e.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    (eval_dir / "final" / "final_launch.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    (eval_dir / "baseline" / "baseline_official.json").write_text(json.dumps({
        "baseline_throughput_tok_s": 604.8,
        "plateau_median_tok_s": 604.8,
        "server_flags": "--trust-remote-code --kv-cache-dtype fp8_e4m3",
        "server_env": "",
        "serving_config": {"backend": "vllm", "tp": 8},
    }), encoding="utf-8")
    (eval_dir / "baseline" / "bench_summary.json").write_text(json.dumps({
        "output_throughput_tok_s_median": 601.786, "ttft_ms_median": 1958.57,
        "tpot_ms_median": 103.976,
    }), encoding="utf-8")
    (eval_dir / "validation" / "final" / "bench_summary.json").write_text(json.dumps({
        "output_throughput_tok_s_median": 594.712, "ttft_ms_median": 1892.889,
        "tpot_ms_median": 105.142,
    }), encoding="utf-8")
    # A REJECTED head (do-no-harm) — must NOT be salvaged as a win.
    (eval_dir / "overlay" / "cand_mla_decode_fwd" / "integrate_result.json").write_text(
        json.dumps({"short_name": "mla_decode_fwd", "gate": "rejected",
                    "isolated_speedup": 13.1452, "output_parity": "not_measured"}),
        encoding="utf-8")
    return eval_dir


def test_recover_completed_no_gain_synthesizes_no_gain(tmp_path):
    eval_dir = _make_no_gain_eval_dir(tmp_path)
    wf = rx._recover_completed_no_gain(eval_dir)
    assert wf is not None
    assert wf["recovered_no_gain"] is True
    assert wf["baseline_throughput_tok_s"] == pytest.approx(604.8)
    # Empty overlay => served path unchanged => final == baseline, speedup 1.0.
    assert wf["final_throughput_tok_s"] == pytest.approx(604.8)
    assert wf["throughput_speedup"] == pytest.approx(1.0)
    assert wf["accepted_kernels"] == []


def test_recover_workflow_return_no_gain_not_parse_error(tmp_path):
    """The killer regression: a completed run with a REJECTED candidate and no
    director json must recover as no_gain — never None (workflow_parse_error)."""
    eval_dir = _make_no_gain_eval_dir(tmp_path)
    wf = rx._recover_workflow_return(eval_dir.parent)
    assert wf is not None, "completed no-gain run must NOT recover as None"
    assert wf.get("recovered_no_gain") is True
    out = rx.normalize_result(_handoff(eval_dir), wf)
    assert out["status"] == "no_gain"
    assert out["baseline_throughput_tok_s"] == pytest.approx(604.8)
    # ttft/tpot come from the same-session validation bench summary.
    assert out["ttft_ms"] == pytest.approx(1892.889)
    # final_launch_script falls back to the real on-disk bundle.
    assert out["final_launch_script"].endswith("final/final_launch.sh")


def test_a_no_gain_salvage_has_no_stack_to_credit_validate_legs_to(tmp_path):
    eval_dir = _make_no_gain_eval_dir(tmp_path)
    _validation_leg(eval_dir, "base", 600.0)
    _validation_leg(eval_dir, "final", 660.0)
    wf = rx._recover_workflow_return(eval_dir.parent)
    assert wf.get("recovered_no_gain") is True and not wf.get("recovered_validation_legs")
    assert wf["throughput_speedup"] == pytest.approx(1.0)


def test_a_run_cut_off_before_finalize_is_not_no_gain(tmp_path):
    """A run stopped mid-optimization has a measured baseline too; without the
    Finalize bundle it must surface as an error, not as "finished, found nothing"."""
    eval_dir = _make_no_gain_eval_dir(tmp_path)
    (eval_dir / "final" / "final_launch.sh").unlink()
    assert rx._recover_completed_no_gain(eval_dir) is None
    assert rx._recover_workflow_return(eval_dir.parent) is None


def test_no_baseline_still_errors(tmp_path):
    """No measured baseline at all => genuinely nothing => None (-> error)."""
    eval_dir = tmp_path / "e2e_bare"
    (eval_dir / "overlay").mkdir(parents=True)
    assert rx._recover_completed_no_gain(eval_dir) is None


def _make_agentx_no_gain_eval_dir(tmp_path: Path, basis: str) -> Path:
    """An AgentX run that finished without a win, as the workflow leaves it: Setup's
    summary is off the output axis, where bench_summarize.py leaves the output
    throughput alias null, and nothing writes baseline_official.json."""
    eval_dir = tmp_path / "e2e_agentx_nogain"
    (eval_dir / "baseline").mkdir(parents=True)
    (eval_dir / "final").mkdir(parents=True)
    (eval_dir / "bench_e2e.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    (eval_dir / "final" / "final_launch.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
    (eval_dir / "baseline" / "bench_summary.json").write_text(json.dumps({
        "metric_basis": basis,
        "throughput_tok_s_median": 113.325,
        "output_throughput_tok_s_median": None,
    }), encoding="utf-8")
    return eval_dir


@pytest.mark.parametrize("basis", ["p90_intvty_inferencex", "aggregate_total_token_tok_s"])
def test_no_gain_recovery_reads_the_selected_metric_basis(tmp_path, basis):
    """Off the output axis only throughput_tok_s_median carries the baseline; a
    finished no-win run must still recover as no_gain, not fall through to an error."""
    eval_dir = _make_agentx_no_gain_eval_dir(tmp_path, basis)
    wf = rx._recover_workflow_return(eval_dir.parent)
    assert wf is not None and wf.get("recovered_no_gain") is True
    assert wf["baseline_throughput_tok_s"] == pytest.approx(113.325)
    assert wf["final_throughput_tok_s"] == pytest.approx(113.325)
    out = rx.normalize_result(_handoff(eval_dir), wf)
    assert out["status"] == "no_gain"
    assert out["metric_basis"] == basis
    assert out["baseline_throughput_tok_s"] == pytest.approx(113.325)


def test_no_gain_recovery_still_reads_a_summary_with_only_the_output_alias(tmp_path):
    eval_dir = _make_no_gain_eval_dir(tmp_path)
    (eval_dir / "baseline" / "baseline_official.json").unlink()
    wf = rx._recover_completed_no_gain(eval_dir)
    assert wf is not None
    assert wf["baseline_throughput_tok_s"] == pytest.approx(601.786)


def test_phase_reached_follows_what_each_phase_leaves_on_disk(tmp_path):
    assert rx._phase_reached("") == ""
    assert rx._phase_reached(tmp_path / "absent") == ""
    eval_dir = tmp_path / "e2e_phase"
    eval_dir.mkdir()
    assert rx._phase_reached(eval_dir) == "setup"
    (eval_dir / "baseline").mkdir()
    (eval_dir / "baseline" / "bench_summary.json").write_text("{}", encoding="utf-8")
    assert rx._phase_reached(eval_dir) == "search"
    fence = eval_dir / rx.FINAL_PHASE_FENCE_FILE
    for stage in ("finalize", "validate"):
        fence.write_text(json.dumps({"stage": stage, "at": "t", "stopped": 0}), encoding="utf-8")
        assert rx._phase_reached(str(eval_dir)) == stage
    fence.write_text("[]", encoding="utf-8")
    assert rx._phase_reached(eval_dir) == "search"


def test_phase_fence_matches_the_reaper_and_the_workflow():
    spec = importlib.util.spec_from_file_location(
        "run_reaper", rx.E2E_DIR / "scripts" / "run_reaper.py")
    reaper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reaper)
    assert reaper.FENCE_FILE == rx.FINAL_PHASE_FENCE_FILE
    workflow = rx.E2E_SCRIPT.read_text(encoding="utf-8")
    assert set(re.findall(r"finalPhaseFence\('(\w+)'", workflow)) == set(rx.FINAL_PHASE_STAGES)


def test_workflow_done_marker_ignores_final_launch(tmp_path):
    """final/final_launch.sh (Finalize, pre-Validate) must NOT count as done;
    only the post-Validate terminal markers (director_e2e_validation.json /
    workflow_return.json) do."""
    eval_dir = tmp_path / "e2e_marker"
    (eval_dir / "final").mkdir(parents=True)
    (eval_dir / "final" / "final_launch.sh").write_text("x", encoding="utf-8")
    assert rx._workflow_done_on_disk(str(eval_dir)) is False
    (eval_dir / "director_e2e_validation.json").write_text("{}", encoding="utf-8")
    assert rx._workflow_done_on_disk(str(eval_dir)) is True


def test_workflow_done_marker_accepts_canonical_return(tmp_path):
    """The workflow's canonical handoff (workflow_return.json) is its LAST act and
    is itself a terminal done-marker, even without director_e2e_validation.json."""
    eval_dir = tmp_path / "e2e_canon_marker"
    eval_dir.mkdir(parents=True)
    assert rx._workflow_done_on_disk(str(eval_dir)) is False
    (eval_dir / rx.WORKFLOW_RETURN_FILE).write_text(
        json.dumps({"schema_version": 1, "eval_dir": str(eval_dir)}), encoding="utf-8")
    assert rx._workflow_done_on_disk(str(eval_dir)) is True


def test_discover_eval_dir_ignores_a_pin_from_another_root(tmp_path, monkeypatch):
    """A process-scoped stale pin must not override the caller's explicit root."""
    exp_root = tmp_path / "requested"
    expected = exp_root / "e2e_current"
    expected.mkdir(parents=True)
    foreign = tmp_path / "other" / "e2e_previous"
    foreign.mkdir(parents=True)
    monkeypatch.setenv("GEAK_EVAL_DIR", str(foreign))

    assert rx._discover_eval_dir(exp_root) == expected


# ── canonical-artifact contract (the perfect-cooperation handoff) ───────────

def test_recover_trusts_workflow_written_canonical(tmp_path):
    """A workflow-WRITTEN canonical workflow_return.json (schema_version, NO
    recovery markers) is the source of truth: returned verbatim, not re-derived."""
    eval_dir = _make_eval_dir(tmp_path, accepted=True, with_validation=False)
    canonical = {
        "schema_version": 1, "mode": "e2e", "eval_dir": str(eval_dir),
        "baseline_throughput_tok_s": 461.314, "final_throughput_tok_s": 600.0,
        "throughput_speedup": 1.30, "output_parity": "pass",
        "accepted_kernels": [{"short_name": "fused_moe_kernel_gptq_awq"}],
    }
    (eval_dir / rx.WORKFLOW_RETURN_FILE).write_text(json.dumps(canonical), encoding="utf-8")
    wf = rx._recover_workflow_return(eval_dir.parent)
    # Returned verbatim — NOT re-derived from the (lower, 535.352) intermediate.
    assert wf["final_throughput_tok_s"] == pytest.approx(600.0)
    assert not wf.get("recovered_intermediate")
    out = rx.normalize_result(_handoff(eval_dir), wf)
    assert out["result_source"] == "workflow_return"


def test_recover_redrives_our_own_recovered_persist(tmp_path):
    """A workflow_return.json WE previously wrote from disk recovery (carries a
    recovered_* flag) must NOT shadow fresh recovery — it is re-derived so later
    recovery improvements (e.g. newly-extracted latency) take effect."""
    eval_dir = _make_eval_dir(tmp_path, accepted=True, with_validation=False)
    stale = {
        "schema_version": 1, "eval_dir": str(eval_dir),
        "final_throughput_tok_s": 535.352, "throughput_speedup": 1.16,
        "recovered_intermediate": True,  # written by our OWN recovery
    }
    (eval_dir / rx.WORKFLOW_RETURN_FILE).write_text(json.dumps(stale), encoding="utf-8")
    wf = rx._recover_workflow_return(eval_dir.parent)
    # Re-derived fresh from the intermediate (the fixture carries apply_* config).
    assert wf.get("recovered_intermediate") is True
    assert wf["accepted_config"]["flags"] == "--max-num-batched-tokens 16384"


def test_normalize_reconciles_crashed_validate_with_accepted_win(tmp_path):
    """The Kimi-K2.6 20260625T130314Z bug: the workflow ACCEPTED a head (A/B
    +18.93%) but the final Validate bench CRASHED, so the live return carried
    final_throughput_tok_s=0 / throughput_speedup=0. result.json must NOT report
    no_gain — it reconciles from the on-disk accepted integrate A/B."""
    eval_dir = _make_eval_dir(tmp_path, accepted=True, with_validation=False)
    # Live return: a real accepted head, but degenerate final/speedup (crash).
    wf = {
        "eval_dir": str(eval_dir),
        "baseline_throughput_tok_s": 255.049,
        "final_throughput_tok_s": 0,
        "throughput_speedup": 0,
        "validation_status": "flagged_no_number_used_carried_ab",
        "accepted_heads": [{
            "short_name": "fused_moe_kernel_gptq_awq",
            "op_kind": "gemm", "backend": "triton", "kind": "env",
            "e2e_delta_pct": 16.049, "isolated": 1.5902,
        }],
        "accepted_kernels": [],
    }
    out = rx.normalize_result(_handoff(eval_dir), wf)
    assert out["status"] == "ok", "an accepted same-session win must never read as no_gain"
    assert out["throughput_speedup"] == pytest.approx(535.352 / 461.314)
    assert out["final_throughput_tok_s"] == pytest.approx(535.352)
    # Provenance is honest: the number came from the disk intermediate A/B.
    assert out["result_source"] == "disk_intermediate_win"
    # The accepted head metadata from the live return is preserved.
    assert out["accepted_heads"][0]["short_name"] == "fused_moe_kernel_gptq_awq"


def test_normalize_does_not_reconcile_genuine_no_gain(tmp_path):
    """A return that accepted NOTHING (empty heads/kernels) with speedup 1.0 is a
    legitimate no_gain — the reconciliation guard must leave it untouched."""
    eval_dir = _make_eval_dir(tmp_path, accepted=True, with_validation=False)
    wf = {
        "eval_dir": str(eval_dir),
        "baseline_throughput_tok_s": 255.049,
        "final_throughput_tok_s": 255.049,
        "throughput_speedup": 1.0,
        "accepted_heads": [],
        "accepted_kernels": [],
    }
    out = rx.normalize_result(_handoff(eval_dir), wf)
    assert out["status"] == "no_gain"
    assert out["result_source"] == "workflow_return"


# ── validated-win ATTRIBUTION backfill (the Qwen3.5-27B-FP8 director-override) ─

def test_normalize_backfills_validated_win_attribution_head(tmp_path):
    """A live return with a Director validated_win (speedup 1.59) but EMPTY
    accepted_heads AND accepted_kernels: the winning head was ledgered 'dead_end'
    by the single-head Amdahl guard and the Director's override never wrote it
    back. normalize_result must recover the attribution into accepted_heads (from
    the in-run ledger, routed by headQueue), tagged director_override — while
    accepted_kernels stays [] (it was NOT an authored kernel)."""
    eval_dir = tmp_path / "e2e_validated_dropped"
    eval_dir.mkdir(parents=True)
    (eval_dir / "director_e2e_validation.json").write_text(json.dumps({
        "validation_status": "validated_win",
        "throughput_speedup": 1.5948,
        "director_verified_throughput_tok_s": 1684.6,
        "baseline_throughput_tok_s": 1058.9,
        "output_parity": "pass",
    }), encoding="utf-8")
    wf = {
        "eval_dir": str(eval_dir),
        "throughput_speedup": 1.5948,
        "final_throughput_tok_s": 1684.6,
        "baseline_throughput_tok_s": 1058.9,
        "validation_status": "validated_win",
        "accepted_heads": [],
        "accepted_kernels": [],
        "accepted_config": {"flags": "--context-length 6144", "env": "SGLANG_USE_AITER=1"},
        "state": {
            "headQueue": [
                {"id": "h0", "short_name": "fp8 a8w8 blockscale GEMM — up/gate", "pct_gpu_time": 33.74},
                {"id": "h1", "short_name": "fp8 a8w8 blockscale GEMM — down-proj", "pct_gpu_time": 16.08},
            ],
            "kernelQueue": [
                {"id": "k0", "short_name": "chunk_gated_delta_rule_fwd_kernel", "pct_gpu_time": 2.04},
            ],
            "history": {"ledger": [
                {"direction": "fp8 a8w8 blockscale GEMM — up/gate",
                 "isolated_speedup": 1.72, "e2e_delta_pct": 58.99, "verdict": "dead_end",
                 "lesson": "implausible_speedup (+59.0% >> Amdahl ceiling +16.4%)"},
            ]},
        },
    }
    out = rx.normalize_result(_handoff(eval_dir), wf)
    assert out["status"] == "ok"
    assert out["result_source"] == "workflow_return"
    # accepted_kernels stays empty (the win was NOT an authored kernel).
    assert out["accepted_kernels"] == []
    # the head win is recovered into accepted_heads, tagged director_override.
    assert len(out["accepted_heads"]) == 1
    head = out["accepted_heads"][0]
    assert head["short_name"] == "fp8 a8w8 blockscale GEMM — up/gate"
    assert head["accepted_via"] == "director_override"
    assert head["e2e_delta_pct"] == pytest.approx(58.99)


def test_normalize_backfill_routes_kernel_from_kernelqueue(tmp_path):
    """When the dropped winner matches the kernelQueue (an editable kernel, not a
    head), the backfill routes it to accepted_kernels — not accepted_heads."""
    eval_dir = tmp_path / "e2e_validated_kernel"
    eval_dir.mkdir(parents=True)
    (eval_dir / "director_e2e_validation.json").write_text(json.dumps({
        "validation_status": "validated_win", "throughput_speedup": 1.2,
    }), encoding="utf-8")
    wf = {
        "eval_dir": str(eval_dir), "throughput_speedup": 1.2,
        "validation_status": "validated_win",
        "accepted_heads": [], "accepted_kernels": [],
        "state": {
            "headQueue": [{"short_name": "some_gemm_head", "pct_gpu_time": 30}],
            "kernelQueue": [{"short_name": "fused_recurrent_gated_delta", "pct_gpu_time": 3}],
            "history": {"ledger": [
                {"direction": "fused_recurrent_gated_delta", "isolated_speedup": 1.4,
                 "e2e_delta_pct": 8.0, "verdict": "confirmed"},
            ]},
        },
    }
    out = rx.normalize_result(_handoff(eval_dir), wf)
    assert out["accepted_heads"] == []
    assert len(out["accepted_kernels"]) == 1
    assert out["accepted_kernels"][0]["short_name"] == "fused_recurrent_gated_delta"
    assert out["accepted_kernels"][0]["accepted_via"] == "director_override"


def test_normalize_backfill_noop_without_validated_win(tmp_path):
    """Do-no-harm: a positive-speedup return WITHOUT a Director validated_win must
    NOT be backfilled (the guard requires the override signal) — empty attribution
    lists stay empty, never fabricated."""
    eval_dir = tmp_path / "e2e_no_validated"
    eval_dir.mkdir(parents=True)
    (eval_dir / "director_e2e_validation.json").write_text(json.dumps({
        "validation_status": "flagged", "throughput_speedup": 1.3,
    }), encoding="utf-8")
    wf = {
        "eval_dir": str(eval_dir), "throughput_speedup": 1.3,
        "accepted_heads": [], "accepted_kernels": [],
        "state": {"headQueue": [{"short_name": "x", "pct_gpu_time": 30}],
                  "history": {"ledger": [{"direction": "x", "e2e_delta_pct": 20.0}]}},
    }
    out = rx.normalize_result(_handoff(eval_dir), wf)
    assert out["accepted_heads"] == []
    assert out["accepted_kernels"] == []


def test_result_source_no_gain(tmp_path):
    eval_dir = _make_no_gain_eval_dir(tmp_path)
    wf = rx._recover_workflow_return(eval_dir.parent)
    out = rx.normalize_result(_handoff(eval_dir), wf)
    assert out["result_source"] == "disk_no_gain_synthesis"


def test_result_source_director_validation(tmp_path):
    eval_dir = _make_eval_dir(tmp_path, accepted=True, with_validation=True)
    wf = rx._recover_workflow_return(eval_dir.parent)
    out = rx.normalize_result(_handoff(eval_dir), wf)
    assert out["result_source"] == "disk_director_validation"


# ── adopted serving-config recovery (config/sweep_results.json) ──────────────
# A run that crashed AFTER the sweep adopted a warm-start / ck_tune config used to
# be recovered from baseline/ only, silently discarding the validated config gain
# (the Qwen3-14B +65.35% case: 5214.3 tok/s adopted -> reported 3153.5, 1.0x).

def _write_sweep(eval_dir: Path, *, baseline_tput: float, best_tput: float,
                 speedup: float, flags: str = "--max-model-len 6144",
                 env: str = "VLLM_ROCM_USE_AITER=1",
                 base_flags: str = "--max-model-len 6144", base_env: str = "") -> None:
    (eval_dir / "config").mkdir(parents=True, exist_ok=True)
    (eval_dir / "config" / "sweep_results.json").write_text(json.dumps({
        "phase": "sweep", "backend": "vllm", "noise_band_pct": 0.5,
        "baseline": {"throughput_tok_s_median": baseline_tput,
                     "flags": base_flags, "env": base_env},
        "accepted_flags": flags, "accepted_env": env,
        "best_throughput_tok_s": best_tput,
        "throughput_speedup_vs_baseline": speedup,
    }), encoding="utf-8")


def test_recover_config_only_win_from_sweep(tmp_path):
    """No accepted kernel, but the sweep adopted a config that beats baseline: the
    adopted config is the final floor, NOT the default baseline (speedup > 1)."""
    eval_dir = _make_no_gain_eval_dir(tmp_path)  # baseline + a REJECTED kernel only
    _write_sweep(eval_dir, baseline_tput=3153.524, best_tput=5214.345, speedup=1.6535)
    wf = rx._recover_workflow_return(eval_dir.parent)
    assert wf["recovered_config_only"] is True
    assert wf["recovered_intermediate"] is True
    assert not wf.get("recovered_no_gain")
    assert wf["baseline_throughput_tok_s"] == pytest.approx(3153.524)
    assert wf["final_throughput_tok_s"] == pytest.approx(5214.345)
    assert wf["throughput_speedup"] == pytest.approx(1.6535)
    assert "VLLM_ROCM_USE_AITER=1" in wf["accepted_config"]["env"]
    out = rx.normalize_result(_handoff(eval_dir), wf)
    assert out["status"] == "ok", "an adopted config gain must never read as no_gain"
    assert out["result_source"] == "disk_intermediate_win"


def test_recover_no_gain_when_sweep_kept_nothing(tmp_path):
    """A sweep that kept the baseline config (no change / no gain) stays no_gain —
    the config tier must not manufacture a win."""
    eval_dir = _make_no_gain_eval_dir(tmp_path)
    _write_sweep(eval_dir, baseline_tput=604.8, best_tput=604.8, speedup=1.0,
                 flags="--trust-remote-code --kv-cache-dtype fp8_e4m3", env="",
                 base_flags="--trust-remote-code --kv-cache-dtype fp8_e4m3", base_env="")
    wf = rx._recover_workflow_return(eval_dir.parent)
    assert wf.get("recovered_no_gain") is True
    assert not wf.get("recovered_config_only")
    out = rx.normalize_result(_handoff(eval_dir), wf)
    assert out["status"] == "no_gain"
    assert out["result_source"] == "disk_no_gain_synthesis"


def test_intermediate_win_restacks_over_default_baseline(tmp_path):
    """A kernel win whose ref leg ran ON the adopted config must credit the FULL
    stack (config ⊕ kernel) vs the default baseline, and carry the config's
    flags/env forward for a reproducible relaunch."""
    eval_dir = _make_eval_dir(tmp_path, accepted=True)  # ref_med 461.314, cand 535.352
    # Adopted config: default 400 -> config-applied ~461.3 (== the kernel ref leg).
    _write_sweep(eval_dir, baseline_tput=400.0, best_tput=461.314, speedup=1.1533,
                 flags="--max-model-len 6144", env="VLLM_ROCM_USE_AITER=1")
    wf = rx._recover_best_intermediate_win(eval_dir)
    assert wf["config_restacked_over_default"] is True
    assert wf["baseline_throughput_tok_s"] == pytest.approx(400.0)
    assert wf["final_throughput_tok_s"] == pytest.approx(535.352)
    assert wf["throughput_speedup"] == pytest.approx(535.352 / 400.0)  # full stack
    assert "VLLM_ROCM_USE_AITER=1" in wf["accepted_config"]["env"]
    assert "--max-model-len 6144" in wf["accepted_config"]["flags"]


def test_intermediate_win_no_restack_when_ref_below_config(tmp_path):
    """If the kernel A/B ran against the RAW baseline (ref leg well below the
    config-applied throughput), do NOT re-base — that would double-count. The
    config is still carried in accepted_config as a reproducible lead."""
    eval_dir = _make_eval_dir(tmp_path, accepted=True)  # ref_med 461.314
    # Config-applied best (900) is far above the kernel's ref leg (461.3) => the
    # kernel was NOT measured on the config; re-basing would fabricate a gain.
    _write_sweep(eval_dir, baseline_tput=800.0, best_tput=900.0, speedup=1.125,
                 flags="--max-model-len 6144", env="VLLM_ROCM_USE_AITER=1")
    wf = rx._recover_best_intermediate_win(eval_dir)
    assert not wf.get("config_restacked_over_default")
    assert wf["baseline_throughput_tok_s"] == pytest.approx(461.314)  # unchanged
    assert wf["throughput_speedup"] == pytest.approx(535.352 / 461.314)
    assert "VLLM_ROCM_USE_AITER=1" in wf["accepted_config"]["env"]


def test_result_source_live_workflow_return(tmp_path):
    """A live (scraped) workflow return — no recovery flags — is the canonical
    source and stamps result_source=workflow_return."""
    eval_dir = _make_eval_dir(tmp_path, with_validation=True)
    wf = {"eval_dir": str(eval_dir), "throughput_speedup": 1.16,
          "final_throughput_tok_s": 535.352, "baseline_throughput_tok_s": 461.314}
    out = rx.normalize_result(_handoff(eval_dir), wf)
    assert out["result_source"] == "workflow_return"


# ── guaranteed emit in main() ───────────────────────────────────────────────

def _run_main(monkeypatch, tmp_path, eval_dir, *, invoke, handoff_extra=None):
    monkeypatch.setattr(rx, "invoke_workflow", invoke)
    monkeypatch.setattr(rx, "apply_bench_client", lambda h: "native")
    monkeypatch.setattr(rx, "apply_bench_protocol", lambda h: {})
    # main() writes these into os.environ; scope them to the test so a later test file does not
    # inherit this run's eval dir.
    for name in (rx.RUN_MARK_ENV, "GEAK_EVAL_DIR", "GEAK_PROTECTED_PGIDS", "BENCH_LAUNCHER", "BENCH_COLD_FINAL"):
        monkeypatch.setenv(name, "")
    hp = tmp_path / "handoff.json"
    rp = tmp_path / "out" / "result.json"
    handoff = _handoff(eval_dir)
    handoff.update(handoff_extra or {})
    hp.write_text(json.dumps(handoff), encoding="utf-8")
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    try:
        rc = rx.main([str(hp), str(rp)])
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
    return rc, rp


def test_emit_on_success(monkeypatch, tmp_path):
    eval_dir = _make_eval_dir(tmp_path, with_validation=True)
    report = eval_dir / "final_report.md"
    report.write_text("# GEAK final report\n", encoding="utf-8")

    def ok_invoke(prompt, t, ed, ps_args=None):
        return {"eval_dir": str(eval_dir), "throughput_speedup": 1.16,
                "final_throughput_tok_s": 535.352,
                "baseline_throughput_tok_s": 461.314,
                "report_path": str(report)}

    previous_sigterm = signal.getsignal(signal.SIGTERM)
    rc, rp = _run_main(
        monkeypatch,
        tmp_path,
        eval_dir,
        invoke=ok_invoke,
        handoff_extra={
            "raw_baseline_tput": 430.0,
            "orchestrator_best_tput_same_config": 460.0,
        },
    )
    assert signal.getsignal(signal.SIGTERM) == previous_sigterm
    assert rp.is_file(), "result.json MUST exist on success"
    out = json.loads(rp.read_text())
    assert out["status"] == "ok"
    assert out["schema_version"] == 2
    assert out["baseline_alignment"]["status"] == "aligned"
    assert out["baseline_basis"]["measurement_divergence_pct"] == out[
        "baseline_basis"
    ]["current_best_same_config_divergence_pct"]
    assert "baseline_divergence_pct" not in out["baseline_basis"]
    rendered = report.read_text(encoding="utf-8")
    assert rendered.count(rx.BASELINE_ALIGNMENT_BEGIN) == 1
    assert (eval_dir / "kernel_journey.json").is_file()


def test_emit_when_workflow_raises_but_disk_has_intermediate(monkeypatch, tmp_path):
    """The killer case: workflow dies before Validate, but an accepted
    intermediate is on disk -> result.json MUST still be ok (not discarded)."""
    eval_dir = _make_eval_dir(tmp_path, accepted=True, with_validation=False)
    report = eval_dir / "final_report.md"
    report.write_text("# Recovered GEAK report\n", encoding="utf-8")

    def boom(prompt, t, ed, ps_args=None):
        raise TimeoutError("budget expired before Validate")

    rc, rp = _run_main(
        monkeypatch,
        tmp_path,
        eval_dir,
        invoke=boom,
        handoff_extra={
            "raw_baseline_tput": 430.0,
            "orchestrator_best_tput_same_config": 461.0,
        },
    )
    assert rp.is_file(), "result.json MUST exist even when workflow raised"
    out = json.loads(rp.read_text())
    assert out["status"] == "ok"
    assert out.get("recovered_from_disk") is True
    assert out["final_throughput_tok_s"] == pytest.approx(535.352)
    assert out["baseline_alignment"]["status"] == "aligned"
    assert report.read_text(encoding="utf-8").count(
        rx.BASELINE_ALIGNMENT_BEGIN
    ) == 1
    assert (eval_dir / "kernel_journey.json").is_file()


def test_emit_error_when_nothing_on_disk(monkeypatch, tmp_path):
    """No measured effect at all -> still MUST emit a parseable error file AND an
    honest (kernels-empty) kernel_journey.json that carries the failure status."""
    eval_dir = tmp_path / "e2e_empty"
    eval_dir.mkdir()

    def boom(prompt, t, ed, ps_args=None):
        raise RuntimeError("crashed immediately")

    rc, rp = _run_main(monkeypatch, tmp_path, eval_dir, invoke=boom)
    assert rp.is_file(), "result.json MUST exist even with nothing to recover"
    out = json.loads(rp.read_text())
    assert out["status"] in ("error", "timeout")
    assert rc == 1
    # kernel_journey.json is a GUARANTEED file too — present even on a pure error,
    # with empty kernels (never fabricated) and the run status recorded.
    kj = eval_dir / "kernel_journey.json"
    assert kj.is_file(), "kernel_journey.json MUST exist even on a pure error"
    journey = json.loads(kj.read_text())
    assert journey["kernels"] == []
    assert journey["status"] in ("error", "timeout")
    assert out["kernel_journey_path"] == str(kj)


# ── kernel_journey guaranteed-emit + failure surfacing ──────────────────────

def test_write_kernel_journey_empty_on_no_wf(tmp_path):
    """wf is None -> a valid empty-kernels journey is still written (not dropped)."""
    eval_dir = tmp_path / "e2e_kj_none"
    eval_dir.mkdir()
    out = {"status": "error", "error_class": "runner_error", "error": "boom"}
    path = rx._write_kernel_journey(eval_dir, None, out)
    journey = json.loads(Path(path).read_text())
    assert journey["kernels"] == []
    assert journey["discovery_runs"] == []
    assert journey["status"] == "error"
    assert journey["versions"]["geak"]["tool"] == "geak"


def test_write_kernel_journey_falls_back_when_build_raises(tmp_path, monkeypatch):
    """If the FULL build raises, we degrade to a valid empty journey rather than
    dropping the file (and never fabricate kernels)."""
    eval_dir = tmp_path / "e2e_kj_buildfail"
    eval_dir.mkdir()
    monkeypatch.setattr(rx, "build_kernel_journey",
                        lambda wf, n: (_ for _ in ()).throw(ValueError("bad wf")))
    out = {"status": "ok", "eval_dir": str(eval_dir)}
    path = rx._write_kernel_journey(eval_dir, {"eval_dir": str(eval_dir)}, out)
    assert Path(path).is_file()
    assert json.loads(Path(path).read_text())["kernels"] == []


def test_write_kernel_journey_is_atomic(tmp_path):
    eval_dir = tmp_path / "e2e_kj_atomic"
    eval_dir.mkdir()
    rx._write_kernel_journey(eval_dir, None, {"status": "no_gain"})
    assert not (eval_dir / "kernel_journey.json.tmp").exists(), "no .tmp residue"


def test_emit_timeout_still_writes_journey(monkeypatch, tmp_path):
    """A TIMEOUT (the SIGTERM self-stop path raises TimeoutError) with nothing
    recoverable on disk MUST still leave result.json (status=timeout) AND an
    honest empty kernel_journey.json — a timeout must never drop the journey."""
    eval_dir = tmp_path / "e2e_to"
    eval_dir.mkdir()

    def boom(prompt, t, ed, ps_args=None):
        raise TimeoutError("signal 15: self-stop to flush interface files")

    rc, rp = _run_main(monkeypatch, tmp_path, eval_dir, invoke=boom)
    out = json.loads(rp.read_text())
    assert out["status"] == "timeout"
    kj = eval_dir / "kernel_journey.json"
    assert kj.is_file()
    journey = json.loads(kj.read_text())
    assert journey["kernels"] == [] and journey["status"] == "timeout"


def test_emit_surfaces_journey_write_failure(monkeypatch, tmp_path):
    """A journey WRITE failure must be surfaced into result.json (not silently
    dropped) — result.json itself MUST still be emitted."""
    eval_dir = _make_eval_dir(tmp_path, with_validation=True)
    monkeypatch.setattr(rx, "_write_kernel_journey",
                        lambda ed, wf, n: (_ for _ in ()).throw(OSError("disk full")))

    def ok_invoke(prompt, t, ed, ps_args=None):
        return {"eval_dir": str(eval_dir), "throughput_speedup": 1.16,
                "final_throughput_tok_s": 535.352,
                "baseline_throughput_tok_s": 461.314}

    rc, rp = _run_main(monkeypatch, tmp_path, eval_dir, invoke=ok_invoke)
    assert rp.is_file(), "result.json MUST exist even when journey write failed"
    out = json.loads(rp.read_text())
    assert out["status"] == "ok"
    assert "kernel_journey_error" in out
    assert "disk full" in out["kernel_journey_error"]


def test_emit_is_atomic_and_parseable(monkeypatch, tmp_path):
    """No .tmp residue; the emitted file always parses as JSON."""
    eval_dir = _make_eval_dir(tmp_path, with_validation=True)

    def ok_invoke(prompt, t, ed, ps_args=None):
        return {"eval_dir": str(eval_dir), "throughput_speedup": 1.16,
                "final_throughput_tok_s": 535.352}

    rc, rp = _run_main(monkeypatch, tmp_path, eval_dir, invoke=ok_invoke)
    assert rp.is_file()
    json.loads(rp.read_text())  # parseable
    assert not (rp.parent / (rp.name + ".tmp")).exists(), "no .tmp residue"


# ── exit cleanup, after the guaranteed emit ─────────────────────────────────

@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="the exit cleanup reads /proc")
def test_exit_stops_a_detached_leg_once_result_json_is_written(monkeypatch, tmp_path):
    """A leg an abandoned agent started with setsid outlives the workflow, and the caller's next server boot
    fails its memory-balance check on the GPUs that leg still holds. The runner's exit stops it -- only after
    result.json is on disk, so a slow stop can never cost the interface files."""
    eval_dir = tmp_path / "e2e_leftover"
    eval_dir.mkdir()
    legs = []

    def boom(prompt, t, ed, ps_args=None):
        legs.append(subprocess.Popen(["sleep", "300"], start_new_session=True, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        raise TimeoutError("signal 15: self-stop to flush interface files")

    reaper = rx._run_reaper()
    real_reap = reaper.reap
    seen = []

    def reap(eval_dir_arg, **kw):
        seen.append(((tmp_path / "out" / "result.json").is_file(), kw.get("mode")))
        return real_reap(eval_dir_arg, **{**kw, "term_grace_s": 5.0, "kill_wait_s": 5.0})

    monkeypatch.setattr(reaper, "reap", reap)
    rc, rp = _run_main(monkeypatch, tmp_path, eval_dir, invoke=boom)
    try:
        assert seen == [(True, "exit")]
        assert legs[0].wait(timeout=10) == -signal.SIGTERM
    finally:
        for leg in legs:
            if leg.poll() is None:
                leg.kill()
                leg.wait()
    assert json.loads(rp.read_text())["status"] == "timeout"
    run = json.loads((eval_dir / ".geak_run.json").read_text())
    assert os.environ[rx.RUN_MARK_ENV] == run["mark"]


def test_a_failing_exit_cleanup_never_costs_the_result(monkeypatch, tmp_path, capsys):
    eval_dir = tmp_path / "e2e_reaper_fault"
    eval_dir.mkdir()

    def boom(prompt, t, ed, ps_args=None):
        raise TimeoutError("signal 15: self-stop to flush interface files")

    def broken(*args, **kwargs):
        raise OSError("no /proc")

    monkeypatch.setattr(rx._run_reaper(), "reap", broken)
    rc, rp = _run_main(monkeypatch, tmp_path, eval_dir, invoke=boom)
    assert json.loads(rp.read_text())["status"] == "timeout"
    assert "could not stop this run's leftover processes (OSError: no /proc)" in capsys.readouterr().err


def test_an_unmarked_run_still_runs_and_its_exit_stops_nothing(monkeypatch, tmp_path, capsys):
    def unmarkable(eval_dir):
        raise OSError("read-only eval dir")

    monkeypatch.setattr(rx._run_reaper(), "mark_run", unmarkable)
    assert rx._mark_run(str(tmp_path)) is None
    assert "could not mark this run's processes (OSError: read-only eval dir)" in capsys.readouterr().err
    assert rx._stop_run_processes(None, str(tmp_path)) is None


def test_the_exit_line_names_what_is_still_up_and_what_the_reaper_noted(monkeypatch, tmp_path, capsys):
    receipt = {"stopped": [{"pid": 7, "name": "sleep"}], "survivors": [{"pid": 8, "name": "python3 leg.py"}],
               "note": "reaper error: OSError: x"}
    monkeypatch.setattr(rx._run_reaper(), "reap", lambda *args, **kwargs: receipt)
    assert rx._stop_run_processes({"mark": "m"}, str(tmp_path)) is receipt
    assert capsys.readouterr().err == (
        "[run_e2e] exit: stopped 1 process(es) this run left running (sleep); 1 still up: 8 python3 leg.py; "
        "reaper error: OSError: x\n"
    )


def test_the_claude_child_inherits_the_run_mark(monkeypatch):
    assert rx.RUN_MARK_ENV == rx._run_reaper().MARK_ENV
    monkeypatch.setenv(rx.RUN_MARK_ENV, "outer:abc")
    assert rx._sdk_child_env()[rx.RUN_MARK_ENV] == "outer:abc"
    monkeypatch.delenv(rx.RUN_MARK_ENV)
    assert rx.RUN_MARK_ENV not in rx._sdk_child_env()


# ── kernel_journey reconstruction (discovery + config-only win) ─────────────

def test_journey_recovers_discovery_and_config_win(tmp_path):
    """A CONFIG-only win on a discovered hot kernel must NOT yield an empty journey:
    discovery_runs come from profile_topN.json, and the integrated win is a kernels[]
    entry whose tuned flags land in e2e.extra_server_args (not dropped)."""
    eval_dir = tmp_path / "e2e_journey"
    (eval_dir / "profile" / "round_0").mkdir(parents=True)
    (eval_dir / "overlay" / "cand_fused_moe_kernel_gptq_awq").mkdir(parents=True)
    (eval_dir / "overlay" / "cand_fwd_grouped_kernel_stage1").mkdir(parents=True)  # incomplete A/B
    (eval_dir / "profile" / "round_0" / "profile_topN.json").write_text(json.dumps({
        "source": "rocprofv3", "num_distinct_kernels": 213,
        "top_kernels": [
            {"rank": 1, "short_name": "fused_moe_kernel_gptq_awq",
             "name": "fused_moe_kernel_gptq_awq", "pct_gpu_time": 50.64,
             "total_ms": 161920.7, "classification": "triton", "editable": True},
            {"rank": 2, "short_name": "_fwd_grouped_kernel_stage1",
             "name": "_fwd_grouped_kernel_stage1", "pct_gpu_time": 15.55,
             "total_ms": 49709.0, "classification": "triton", "editable": True},
            {"rank": 3, "short_name": "cross_device_reduce_2stage",
             "name": "cross_device_reduce_2stage", "pct_gpu_time": 6.96,
             "classification": "comm", "editable": False},
        ],
    }), encoding="utf-8")
    (eval_dir / "overlay" / "cand_fused_moe_kernel_gptq_awq" / "integrate_result.json").write_text(
        json.dumps({
            "short_name": "fused_moe_kernel_gptq_awq", "winner_kind": "env",
            "apply_flags": "--max-num-batched-tokens 16384",
            "apply_env": "VLLM_TUNED_CONFIG_FOLDER=/x/moe",
            "tuned_config_file": "/x/moe/E=384.json",
            "isolated_speedup": 1.5902, "pct_gpu_time": 50.64,
            "ref_med": 461.314, "cand_med": 535.352,
            "e2e_throughput_tok_s": 535.352,
            "e2e_delta_pct": 16.049, "output_parity": "pass", "gate": "accepted",
        }), encoding="utf-8")

    wf = rx._recover_best_intermediate_win(eval_dir)
    out = rx.normalize_result(_handoff(eval_dir), wf)
    j = rx.build_kernel_journey(wf, out)

    # discovery_runs from the profiler, with selection marked.
    assert len(j["discovery_runs"]) == 1
    disc = j["discovery_runs"][0]
    assert disc["source"] == "bypass" and disc["hot_kernel_count"] == 3
    hot = {h["kernel_id"]: h for h in disc["hot_kernels"]}
    assert hot["fused_moe_kernel_gptq_awq"]["selected_for_optimization"] is True
    # discovery emits the CANONICAL id (leading underscore stripped) so it folds
    # with the overlay-derived kernels[] entry; the raw spelling stays in ``name``.
    assert hot["fwd_grouped_kernel_stage1"]["selected_for_optimization"] is True
    assert hot["fwd_grouped_kernel_stage1"]["name"] == "_fwd_grouped_kernel_stage1"
    assert hot["cross_device_reduce_2stage"]["selected_for_optimization"] is False

    by_id = {k["kernel_id"]: k for k in j["kernels"]}
    # The config win is recorded (NOT dropped), flags in extra_server_args.
    win = by_id["fused_moe_kernel_gptq_awq"]
    assert win["e2e"]["integrated"] is True and win["e2e"]["decision"] == "KEEP"
    assert win["e2e"]["extra_server_args"] == "--max-num-batched-tokens 16384"
    assert win["e2e"]["target_file"] == "/x/moe/E=384.json"
    assert win["backend_result"]["attempts"][0]["correctness_passed"] is True
    # The incomplete A/B is dispatch-only: no fabricated KEEP/FAIL e2e.
    inc = by_id["fwd_grouped_kernel_stage1"]
    assert "e2e" not in inc
    assert inc["dispatch"]["task_group"] == "ab_incomplete"
    assert inc["backend_result"]["attempts"] == []
    # name is UNIFIED with discovery: the kernels[] entry adopts the profiler's
    # real symbol (underscore intact), not the underscore-stripped overlay dir name.
    assert inc["name"] == "_fwd_grouped_kernel_stage1"
    assert inc["name"] == hot["fwd_grouped_kernel_stage1"]["name"]

    # Folding contract: every kernels[] id has a matching discovery hot-kernel id
    # (and vice-versa for the optimized ones) so the orchestrator's assembler
    # produces ONE entry per kernel — never a split discovered/adopted pair.
    assert set(by_id) <= set(hot)


def test_journey_kernel_id_consistent_across_substreams(tmp_path):
    """Regression for the discovery-vs-kernels[] kernel_id split: a profiler hot
    kernel with a leading underscore (``_fwd_grouped_kernel_stage1``) and its
    optimization overlay (``cand_fwd_grouped_kernel_stage1``) MUST surface under
    ONE identical kernel_id in both substreams, or the orchestrator's assembler
    folds them into two journey entries for one kernel."""
    eval_dir = tmp_path / "e2e_kid"
    (eval_dir / "profile" / "round_0").mkdir(parents=True)
    (eval_dir / "overlay" / "cand_fwd_grouped_kernel_stage1").mkdir(parents=True)
    (eval_dir / "profile" / "round_0" / "profile_topN.json").write_text(json.dumps({
        "source": "rocprofv3", "num_distinct_kernels": 7,
        "top_kernels": [
            {"rank": 1, "short_name": "_fwd_grouped_kernel_stage1",
             "name": "_fwd_grouped_kernel_stage1", "pct_gpu_time": 22.0,
             "total_ms": 1234.0, "classification": "triton", "editable": True},
        ],
    }), encoding="utf-8")
    (eval_dir / "overlay" / "cand_fwd_grouped_kernel_stage1"
     / "integrate_result.json").write_text(json.dumps({
        "short_name": "fwd_grouped_kernel_stage1", "winner_kind": "authored",
        "isolated_speedup": 1.4, "e2e_delta_pct": 8.0, "output_parity": "pass",
        "gate": "accepted", "final_patch": "/x/p.diff", "target_callable": "mod.fn",
    }), encoding="utf-8")

    j = rx.build_kernel_journey({"eval_dir": str(eval_dir)}, {"eval_dir": str(eval_dir)})
    disc = j["discovery_runs"][0]["hot_kernels"]
    disc_ids = {h["kernel_id"] for h in disc}
    kernel_ids = {k["kernel_id"] for k in j["kernels"]}
    assert disc_ids == {"fwd_grouped_kernel_stage1"}
    assert kernel_ids == {"fwd_grouped_kernel_stage1"}
    # The single fold key is shared by BOTH substreams (no underscore variant).
    assert disc_ids == kernel_ids
    assert all(not kid.startswith("_") for kid in disc_ids | kernel_ids)
    # name is ALSO unified: both substreams carry the profiler's real symbol
    # (leading underscore intact), while kernel_id stays the stripped fold key.
    disc_names = {h["name"] for h in disc}
    kernel_names = {k["name"] for k in j["kernels"]}
    assert disc_names == {"_fwd_grouped_kernel_stage1"}
    assert kernel_names == {"_fwd_grouped_kernel_stage1"}


def test_journey_rejected_overlay_is_reverted(tmp_path):
    """A rejected (do-no-harm) overlay is recorded as REVERT/REJECTED, not KEEP."""
    eval_dir = tmp_path / "e2e_journey_rej"
    (eval_dir / "overlay" / "cand_mla_decode_fwd").mkdir(parents=True)
    (eval_dir / "overlay" / "cand_mla_decode_fwd" / "integrate_result.json").write_text(
        json.dumps({"short_name": "mla_decode_fwd", "gate": "rejected",
                    "isolated_speedup": 13.1, "e2e_delta_pct": -2.0,
                    "output_parity": "pass", "winner_kind": "authored"}),
        encoding="utf-8")
    j = rx.build_kernel_journey({"eval_dir": str(eval_dir)}, {"eval_dir": str(eval_dir)})
    k = j["kernels"][0]
    assert k["e2e"]["integrated"] is False and k["e2e"]["decision"] == "REJECTED"
    assert k["backend_result"]["attempts"][0]["decision"] == "REVERT"


# ── the final report is a guaranteed interface file ─────────────────────────
#
# Hyperloom #1202: the 20260823 Qwen3.5-27B / gpt-oss-120b / DeepSeek-V4-Pro
# sessions were all killed before the Report phase. Nobody got a report, and
# result.json still advertised report_path=<eval_dir>/final_report.md — a file
# that was never written. Two separate contracts: never lie about a path, and
# always leave a readable report behind.

def test_report_path_is_empty_when_no_report_exists(tmp_path):
    eval_dir = _make_eval_dir(tmp_path, accepted=True)
    out = rx.normalize_result(_handoff(eval_dir), {"eval_dir": str(eval_dir)})
    assert out["report_path"] == "", "a path that does not exist must not be advertised"


def test_report_path_points_at_a_real_report_when_one_exists(tmp_path):
    eval_dir = _make_eval_dir(tmp_path, accepted=True)
    (eval_dir / "final_report.md").write_text("# real report\n", encoding="utf-8")
    out = rx.normalize_result(_handoff(eval_dir), {"eval_dir": str(eval_dir)})
    assert out["report_path"] == str(eval_dir / "final_report.md")


def test_final_launch_script_is_empty_when_finalize_never_ran(tmp_path):
    """Same rule for the launch script: eval_dir/final/ only exists once the
    Finalize phase has run. A killed run must not hand back an unopenable path."""
    eval_dir = _make_eval_dir(tmp_path, accepted=True)
    out = rx.normalize_result(_handoff(eval_dir), {"eval_dir": str(eval_dir)})
    assert out["final_launch_script"] == ""
    (eval_dir / "final").mkdir()
    (eval_dir / "final" / "final_launch.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    out = rx.normalize_result(_handoff(eval_dir), {"eval_dir": str(eval_dir)})
    assert out["final_launch_script"] == str(eval_dir / "final" / "final_launch.sh")


def test_a_killed_run_still_gets_a_synthesized_report(tmp_path):
    eval_dir = _make_eval_dir(tmp_path, accepted=True)
    # The shape a timeout actually leaves behind: a real accepted head whose
    # numbers had to be reconciled off disk because Validate never ran.
    wf = {
        "eval_dir": str(eval_dir),
        "baseline_throughput_tok_s": 255.049,
        "final_throughput_tok_s": 0, "throughput_speedup": 0,
        "accepted_heads": [{"short_name": "fused_moe_kernel_gptq_awq",
                            "op_kind": "gemm", "backend": "triton", "kind": "env",
                            "e2e_delta_pct": 16.049, "isolated": 1.5902}],
        "accepted_kernels": [],
    }
    out = rx.normalize_result(_handoff(eval_dir), wf)
    path = Path(rx._write_final_report_fallback(eval_dir, out, wf))
    assert path.is_file() and path.name == "final_report.md"
    text = path.read_text(encoding="utf-8")
    # The banner is the whole point: nobody may mistake this for the architect's
    # report, or an unvalidated number gets promoted off it.
    assert "SYNTHESIZED" in text
    assert "no independent Director re-measurement" in text
    # It must actually carry the recovered numbers, not just apologize.
    assert "535.35" in text and "disk_intermediate_win" in text
    assert "fused_moe_kernel_gptq_awq" in text


def test_the_synthesized_report_never_overwrites_a_real_one(tmp_path):
    eval_dir = _make_eval_dir(tmp_path, accepted=True)
    (eval_dir / "final_report.md").write_text("# architect report\n", encoding="utf-8")
    out = rx.normalize_result(_handoff(eval_dir), {"eval_dir": str(eval_dir)})
    path = Path(rx._write_final_report_fallback(eval_dir, out, {}))
    assert path.read_text(encoding="utf-8") == "# architect report\n"


def test_the_synthesized_report_surfaces_deferred_ab_work(tmp_path):
    """A/Bs the Finalize-gate dropped at the reserve boundary are deferred, not
    rejected — the report has to say so or they read as failures."""
    eval_dir = _make_eval_dir(tmp_path, accepted=True)
    out = rx.normalize_result(_handoff(eval_dir), {"eval_dir": str(eval_dir)})
    wf = {"pending_integrations": [
        {"short_name": "_fwd_kernel", "isolated": 2.4, "pct_gpu_time": 31.0}]}
    text = Path(rx._write_final_report_fallback(eval_dir, out, wf)).read_text(encoding="utf-8")
    assert "_fwd_kernel" in text and "Deferred" in text


def test_a_no_gain_run_reports_as_a_no_gain(tmp_path):
    eval_dir = _make_no_gain_eval_dir(tmp_path)
    out = rx.normalize_result(_handoff(eval_dir), {"eval_dir": str(eval_dir)})
    text = Path(rx._write_final_report_fallback(eval_dir, out, {})).read_text(encoding="utf-8")
    assert "do-no-harm no-gain" in text


# ── KB write-back on salvage ────────────────────────────────────────────────
# A run that finishes records itself. This path exists only for the ones that died before doing
# so, and it is the reason a crashed run is still worth something to the next one. Two things are
# pinned: the ADDRESS it writes to, because a record filed under the wrong dims is invisible to
# every reader of this deployment, and that no failure here can propagate — the interface files
# are already on disk by the time this runs, so a missed record must never become a failed run.


class _Proc:
    """Stands in for a CompletedProcess without spawning one."""

    def __init__(self, stdout="", stderr="", returncode=0):
        self.stdout, self.stderr, self.returncode = stdout, stderr, returncode


def _kb_identity(**over) -> dict:
    ident = {"dims": {"model": "M", "gfx": "gfx950", "framework": "vllm", "tp": 8},
             "plane": "remote", "store": ""}
    ident.update(over)
    return ident


def _kb_eval_dir(tmp_path: Path, *, identity=_kb_identity(), workflow_return=True) -> Path:
    eval_dir = tmp_path / "e2e_kb"
    eval_dir.mkdir(parents=True, exist_ok=True)
    if identity is not None:
        (eval_dir / rx.KB_IDENTITY_FILE).write_text(json.dumps(identity), encoding="utf-8")
    if workflow_return:
        (eval_dir / rx.WORKFLOW_RETURN_FILE).write_text(
            json.dumps({"throughput_tok_s": 535.4}), encoding="utf-8")
    return eval_dir


def _kb_store(monkeypatch, proc=None, raises=None):
    """Answer for e2e_store.py without running it. Returns the argv it was called with."""
    monkeypatch.delenv("GEAK_E2E_KB_WRITE_BACK", raising=False)
    seen: dict = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        if raises is not None:
            raise raises
        return proc if proc is not None else _Proc(
            stdout=json.dumps({"session_id": "geak-x", "applied": True}))

    monkeypatch.setattr(rx.subprocess, "run", fake_run)
    return seen


def _flag(cmd: list, name: str) -> str:
    return cmd[cmd.index(name) + 1]


def test_kb_write_back_can_be_switched_off(tmp_path, monkeypatch):
    monkeypatch.setenv("GEAK_E2E_KB_WRITE_BACK", "0")
    out = rx._kb_write_back(_kb_eval_dir(tmp_path), {}, {})
    assert out["skipped"] is True and "off" in out["why"]


def test_kb_write_back_defers_to_the_workflows_own_receipt(tmp_path, monkeypatch):
    """Both writers land on the same session id, so running this one after a successful
    workflow write would replace a validated record with a salvaged one."""
    _kb_store(monkeypatch)
    eval_dir = _kb_eval_dir(tmp_path)
    (eval_dir / rx.KB_WRITE_FILE).write_text("{}", encoding="utf-8")
    out = rx._kb_write_back(eval_dir, {}, {})
    assert out["skipped"] is True and rx.KB_WRITE_FILE in out["why"]


@pytest.mark.parametrize("dims", [
    {"model": "", "gfx": "gfx950"},     # no model
    {"model": "M", "gfx": ""},          # no gfx
])
def test_an_unaddressable_record_is_not_written_at_all(tmp_path, monkeypatch, dims):
    """kb/identity folds a missing dimension to `unknown`, which is a page nobody reads.
    Recording nothing is honest; recording it there looks like a healthy write."""
    _kb_store(monkeypatch)
    eval_dir = _kb_eval_dir(tmp_path, identity=_kb_identity(dims=dims))
    assert rx._kb_write_back(eval_dir, {}, {})["skipped"] is True


def test_a_run_with_no_identity_file_is_skipped(tmp_path, monkeypatch):
    """Warm start never ran, or ran before this build wrote the file."""
    _kb_store(monkeypatch)
    eval_dir = _kb_eval_dir(tmp_path, identity=None)
    assert rx._kb_write_back(eval_dir, {}, {})["skipped"] is True


def test_there_has_to_be_a_measurement_to_send(tmp_path, monkeypatch):
    _kb_store(monkeypatch)
    eval_dir = _kb_eval_dir(tmp_path, workflow_return=False)
    out = rx._kb_write_back(eval_dir, {}, {})
    assert out["skipped"] is True and rx.WORKFLOW_RETURN_FILE in out["why"]


def test_the_identity_dims_are_sent_as_the_address(tmp_path, monkeypatch):
    seen = _kb_store(monkeypatch)
    out = rx._kb_write_back(_kb_eval_dir(tmp_path), {}, {})
    cmd = seen["cmd"]
    assert _flag(cmd, "--model") == "M" and _flag(cmd, "--gfx") == "gfx950"
    assert _flag(cmd, "--tp") == "8", "a non-string dim still has to travel"
    assert "--require-win" in cmd and "--apply" in cmd
    assert _flag(cmd, "--measured-by") == "run_e2e:salvage"
    assert out["measured_by"] == "run_e2e:salvage" and out["ok"] is True


def test_the_new_addressing_dims_survive_the_salvage_round_trip(tmp_path, monkeypatch):
    """ep and the workload kind travel the same generic path as every other dim.

    The salvage writer re-derives nothing: it replays the dims the workflow recorded in
    kb_identity.json. So the only way a salvaged record lands on the SAME page as the run that
    died is for these two to make the trip untouched — drop either and the address silently
    reverts to the pre-ep synthetic scheme, which still parses and still writes.
    """
    seen = _kb_store(monkeypatch)
    dims = {"model": "M", "gfx": "gfx950", "tp": 8, "ep": 1,
            "workload-kind": "agentx_trace_replay", "conc": 10}
    rx._kb_write_back(_kb_eval_dir(tmp_path, identity=_kb_identity(dims=dims)), {}, {})
    cmd = seen["cmd"]
    assert _flag(cmd, "--ep") == "1", "ep_1 is written, not inferred from its absence"
    assert _flag(cmd, "--workload-kind") == "agentx_trace_replay"
    assert _flag(cmd, "--conc") == "10"


def test_an_empty_dim_is_dropped_rather_than_sent_blank(tmp_path, monkeypatch):
    """`--precision ''` is not the same request as omitting it: it addresses a page whose
    precision is literally the empty string."""
    seen = _kb_store(monkeypatch)
    dims = {"model": "M", "gfx": "gfx950", "precision": "", "isl": None}
    rx._kb_write_back(_kb_eval_dir(tmp_path, identity=_kb_identity(dims=dims)), {}, {})
    assert "--precision" not in seen["cmd"] and "--isl" not in seen["cmd"]


def test_a_salvaged_measurement_is_recorded_unverified_and_does_not_promote(tmp_path, monkeypatch):
    """The numbers came from artifacts, not from a Validate leg that finished. Promoting on
    them would move the champion pointer onto a result nobody confirmed."""
    seen = _kb_store(monkeypatch)
    out = rx._kb_write_back(_kb_eval_dir(tmp_path), {"recovered_from_disk": True}, {})
    assert _flag(seen["cmd"], "--validated") == "false"
    assert _flag(seen["cmd"], "--validation-basis") == "unverified"
    assert "--no-promote" in seen["cmd"] and out["provisional"] is True


def test_a_recovered_validation_status_is_provisional_too(tmp_path, monkeypatch):
    seen = _kb_store(monkeypatch)
    rx._kb_write_back(_kb_eval_dir(tmp_path), {"validation_status": "recovered_from_legs"}, {})
    assert "--no-promote" in seen["cmd"]


def test_a_validated_run_promotes(tmp_path, monkeypatch):
    seen = _kb_store(monkeypatch)
    out = rx._kb_write_back(_kb_eval_dir(tmp_path), {"validation_status": "validated"}, {})
    assert "--no-promote" not in seen["cmd"] and out["provisional"] is False


def test_a_store_less_local_plane_falls_back_to_the_service(tmp_path, monkeypatch):
    """A local plane with nowhere to put it cannot be opened; the remote one still can."""
    seen = _kb_store(monkeypatch)
    ident = _kb_identity(plane="local", store="")
    rx._kb_write_back(_kb_eval_dir(tmp_path, identity=ident), {}, {})
    assert _flag(seen["cmd"], "--plane") == "remote" and "--store" not in seen["cmd"]


def test_a_local_plane_writes_to_the_store_it_names(tmp_path, monkeypatch):
    seen = _kb_store(monkeypatch)
    ident = _kb_identity(plane="both", store="/kb/store")
    rx._kb_write_back(_kb_eval_dir(tmp_path, identity=ident), {}, {})
    assert _flag(seen["cmd"], "--store") == "/kb/store"
    assert _flag(seen["cmd"], "--plane") == "both"


def test_a_write_that_times_out_is_a_missed_record_not_a_failed_run(tmp_path, monkeypatch):
    _kb_store(monkeypatch, raises=rx.subprocess.TimeoutExpired(cmd="e2e_store", timeout=120))
    out = rx._kb_write_back(_kb_eval_dir(tmp_path), {}, {})
    assert out["ok"] is False and "timed out" in out["why"]


def test_a_write_that_crashes_is_a_missed_record_not_a_failed_run(tmp_path, monkeypatch):
    _kb_store(monkeypatch, raises=OSError("bash is gone"))
    out = rx._kb_write_back(_kb_eval_dir(tmp_path), {}, {})
    assert out["ok"] is False and "OSError" in out["why"]


def test_output_that_is_not_a_receipt_is_reported_with_its_rc(tmp_path, monkeypatch):
    _kb_store(monkeypatch, proc=_Proc(stdout="Traceback...", stderr="boom", returncode=2))
    out = rx._kb_write_back(_kb_eval_dir(tmp_path), {}, {})
    assert out["ok"] is False and out["rc"] == 2 and "boom" in out["why"]


def test_a_nonzero_rc_with_a_receipt_is_still_not_ok(tmp_path, monkeypatch):
    """The receipt is the store's, so it may not carry `ok` at all; the exit status decides."""
    _kb_store(monkeypatch, proc=_Proc(stdout=json.dumps({"session_id": "x"}), returncode=1))
    assert rx._kb_write_back(_kb_eval_dir(tmp_path), {}, {})["ok"] is False


def test_the_receipt_is_left_where_the_workflow_would_have_left_it(tmp_path, monkeypatch):
    """One reader finds either writer's receipt, so it has to be the same filename."""
    _kb_store(monkeypatch)
    eval_dir = _kb_eval_dir(tmp_path)
    rx._kb_write_back(eval_dir, {}, {})
    written = json.loads((eval_dir / rx.KB_WRITE_FILE).read_text(encoding="utf-8"))
    assert written["session_id"] == "geak-x"
    assert written["measured_by"] == "run_e2e:salvage"


def test_an_unwritable_eval_dir_still_returns_the_receipt(tmp_path, monkeypatch):
    """The record already landed in the store; failing to keep our copy of the receipt is not
    a reason to report the write as failed."""
    _kb_store(monkeypatch)
    eval_dir = _kb_eval_dir(tmp_path)

    real_write = Path.write_text

    def no_write(self, *a, **k):
        if self.name == rx.KB_WRITE_FILE:
            raise OSError("read-only")
        return real_write(self, *a, **k)

    monkeypatch.setattr(Path, "write_text", no_write)
    assert rx._kb_write_back(eval_dir, {}, {})["session_id"] == "geak-x"


# ── the direction string ────────────────────────────────────────────────────
# A shortlist key on the KB page. e2e_workflow.js spells it with the same three fragments in the
# same order; a second spelling would split one deployment's history across two shortlists.

@pytest.mark.parametrize("wf,ps,want", [
    ({}, {}, ""),
    ({"accepted_config": {"flags": "--x 1"}}, {}, "config"),
    ({"accepted_config": {"env": "A=1"}}, {}, "config"),
    ({"accepted_kernels": ["k"]}, {}, "kernels"),
    ({"accepted_heads": ["h"]}, {}, "kernels"),
    ({"accepted_config": {"flags": "--x 1"}, "accepted_kernels": ["k"]}, {}, "config+kernels"),
])
def test_the_direction_names_what_the_run_changed(wf, ps, want):
    assert rx._kb_direction(wf, ps) == want


def test_config_that_was_never_moved_is_not_a_direction(tmp_path):
    """The run started with these flags. Reporting them as a config win would credit the
    optimizer for the baseline it was handed."""
    wf = {"accepted_config": {"flags": "--x 1", "env": "A=1"}}
    ps = {"initial_extra_server_args": "--x 1", "initial_extra_env": "A=1"}
    assert rx._kb_direction(wf, ps) == ""



LANE_PATCH = (
    "diff --git a/kernel_src/k.py b/kernel_src/k.py\n"
    "--- a/kernel_src/k.py\n+++ b/kernel_src/k.py\n"
    "@@ -1,2 +1,3 @@\n a\n+b\n c\n"
)


def _make_lane(eval_dir: Path, team: str, *, patch: str = LANE_PATCH, report: bool = True,
               analysis: dict | None = None) -> Path:
    """A kernel lane as the workflow leaves it: <eval_dir>/kernels/_exp/<team>/<task>/."""
    lane = eval_dir / "kernels" / "_exp" / team / "_task"
    lane.mkdir(parents=True)
    (lane / "final_patch.diff").write_text(patch, encoding="utf-8")
    if report:
        (lane / "tech_lead_report.md").write_text("# TechLead Report\n", encoding="utf-8")
    if analysis is not None:
        (lane / "analysis.json").write_text(json.dumps(analysis), encoding="utf-8")
    return lane


def _no_return(prompt, t, ed, ps_args=None):
    raise TimeoutError("signal 15: self-stop to flush interface files")


def test_a_timeout_lists_the_finished_lane_as_an_unvalidated_candidate(monkeypatch, tmp_path):
    eval_dir = tmp_path / "e2e_lane_to"
    lane = _make_lane(
        eval_dir, "team_a_1",
        analysis={"kernel_file": "kernel_src/k.py", "entry_point": "run", "seam": "pkg:op (rebind)"},
    )
    _, rp = _run_main(monkeypatch, tmp_path, eval_dir, invoke=_no_return)
    out = json.loads(rp.read_text())
    assert out["status"] == "timeout"
    assert not out.get("final_patch")
    assert out["recovered_lane_candidates"] == [{
        "lane_dir": str(lane),
        "patch": str(lane / "final_patch.diff"),
        "report": str(lane / "tech_lead_report.md"),
        "kernel_file": "kernel_src/k.py",
        "entry_point": "run",
        "seam": "pkg:op (rebind)",
        "validated": False,
    }]


def test_a_finished_lane_without_analysis_is_still_listed(monkeypatch, tmp_path):
    eval_dir = tmp_path / "e2e_lane_noanalysis"
    _make_lane(eval_dir, "team_a_1")
    _, rp = _run_main(monkeypatch, tmp_path, eval_dir, invoke=_no_return)
    (candidate,) = json.loads(rp.read_text())["recovered_lane_candidates"]
    assert (candidate["kernel_file"], candidate["entry_point"], candidate["seam"]) == ("", "", "")


@pytest.mark.parametrize("lane_kwargs", [
    {"report": False},
    {"patch": "diff --git a/x b/x\n--- a/x\n+++ b/x\n"},
    {"patch": ""},
], ids=["no_report_so_unfinished", "no_hunk", "empty_patch"])
def test_a_lane_that_did_not_finish_or_changes_nothing_is_not_listed(monkeypatch, tmp_path, lane_kwargs):
    eval_dir = tmp_path / "e2e_lane_unfinished"
    _make_lane(eval_dir, "team_a_1", **lane_kwargs)
    _, rp = _run_main(monkeypatch, tmp_path, eval_dir, invoke=_no_return)
    out = json.loads(rp.read_text())
    assert out["status"] == "timeout"
    assert "recovered_lane_candidates" not in out


def test_lane_candidates_are_listed_newest_first(tmp_path):
    eval_dir = tmp_path / "e2e_lane_order"
    old = _make_lane(eval_dir, "team_a_1")
    new = _make_lane(eval_dir, "team_a_2")
    os.utime(old / "final_patch.diff", (1_000, 1_000))
    os.utime(new / "final_patch.diff", (2_000, 2_000))
    assert [c["lane_dir"] for c in rx._recover_lane_candidates(eval_dir)] == [str(new), str(old)]


def test_a_run_with_no_lanes_lists_no_candidates(tmp_path):
    assert rx._recover_lane_candidates(tmp_path / "absent") == []
    (tmp_path / "e2e_bare").mkdir()
    assert rx._recover_lane_candidates(tmp_path / "e2e_bare") == []


def test_a_recovered_workflow_return_does_not_carry_lane_candidates(monkeypatch, tmp_path):
    """The field belongs to a result with no workflow return; a recovered win already says what landed."""
    eval_dir = _make_eval_dir(tmp_path, with_validation=True)
    _make_lane(eval_dir, "team_a_1")
    _, rp = _run_main(monkeypatch, tmp_path, eval_dir, invoke=_no_return)
    assert "recovered_lane_candidates" not in json.loads(rp.read_text())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
