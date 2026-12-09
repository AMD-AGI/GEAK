import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import geak_asm_harness as harness  # noqa: E402
from realcap import telemetry  # noqa: E402


def _sample(sclk, fclk, mclk):
    return {"sclk_mhz": sclk, "fclk_mhz": fclk, "mclk_mhz": mclk,
            "busy_pct": 0.0, "peer_busy_pct": []}


def test_idle_gap_clocks_do_not_set_batch_clocks():
    samples = [_sample(132, 1300, 900)] * 8 + [_sample(2100, 1800, 1300)] * 2
    summary = telemetry.summarize(samples, 2.0)
    assert summary["fclk_mhz"]["median"] == 1300
    assert summary["active_samples"] == 2
    assert harness._telemetry_clocks(summary) == {"fclk": 1800.0, "mclk": 1300.0}


def test_batch_without_active_samples_has_no_clock_evidence():
    summary = telemetry.summarize([_sample(132, 1300, 900)] * 5, 1.0)
    assert harness._telemetry_clocks(summary) is None
    assert harness._telemetry_clocks(None) == {}


def test_legacy_summary_keeps_overall_median():
    assert harness._telemetry_clocks(
        {"fclk_mhz": {"median": 1800.0}, "mclk_mhz": {"median": 1300.0}}
    ) == {"fclk": 1800.0, "mclk": 1300.0}


sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_small_kernel_formal import SHORT_QUIET, _block  # noqa: E402


def _shift(batch_clocks):
    aa = [_block("ABBA", 14.0, 14.0, **SHORT_QUIET)]
    return harness._batch_environment_shift(
        aa, aa, harness._aa_baseline_reference_us(aa), 0.1, 1.15,
        spread_policy=harness._batch_spread_policy(aa, 1.15, 1.12, 0.03),
        clock_reference={"fclk": 1800.0, "mclk": 1300.0},
        batch_clocks=batch_clocks)


def test_no_clock_evidence_is_not_a_clock_shift():
    assert _shift(None) is None


def test_active_clock_change_is_still_a_shift():
    assert _shift({"fclk": 1300.0, "mclk": 900.0})["reasons"] == ["clock_under_load"]
    assert _shift({})["reasons"] == ["clock_under_load"]
