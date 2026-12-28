"""MKDRAFT2 item 5: the drafter acceptance-length judge (judge/draft_accept.py, DRAFTER_DESIGN.md section 8.2, rule P1
with m = 1.0% fixed by the user) on synthetic per-request records, in both directions.

The synthetic server: every prompt i has its own difficulty u_i (shared by all arms: the pairing), each verify step
accepts the longest prefix of the K = Q - 1 draft tokens whose independent draws pass p_k * u_i; tokens per step =
accepted + 1; every request stops at exactly MAX_NEW_TOKENS (the protocol's ignore_eos). Each arm (REF, REF2, DRF)
draws its own trajectories (independent noise). Expected outcomes are set by the generating parameters, never read
back from the judge.
"""
import copy
import json
import os
import subprocess
import sys

import pytest

from conftest import JUDGE

np = pytest.importorskip("numpy")
import draft_accept as DA                                         # noqa: E402

CK = json.load(open(os.path.join(JUDGE, "CONSTANTS.json")))
Q = 6
K = Q - 1
P0 = np.array([0.80, 0.78, 0.76, 0.74, 0.72])
TOK = CK["DRAFT_ACCEPT_MAX_NEW_TOKENS"]
N_ESC = CK["DRAFT_ACCEPT_N_ESCALATE"]
N1 = CK["DRAFT_ACCEPT_N"]


def _difficulty(n, seed=7):
    return np.random.default_rng(seed).uniform(0.85, 1.12, size=n)


def _arm(p, u, seed, extra_noise=0.0):
    """Per-request records of one arm: p [K] acceptance probabilities, u [N] prompt difficulty."""
    rng = np.random.default_rng(seed)
    n = u.shape[0]
    uu = u * (1 + extra_noise * rng.standard_normal(n)) if extra_noise else u
    pk = np.clip(p[None, :] * uu[:, None], 0.0, 0.995)                  # [N, K]
    S = TOK                                                              # never more steps than tokens
    ok = rng.random((n, S, K)) < pk[:, None, :]
    acc = np.cumprod(ok, axis=2).sum(2)                                  # [N, S] accepted drafts per step
    cum = 1 + np.cumsum(acc + 1, axis=1)                                 # the prefill gives token 1
    ver = (cum < TOK).sum(1) + 1                                         # steps until MAX_NEW_TOKENS reached
    out = []
    for i in range(n):
        h = np.bincount(acc[i, :ver[i]], minlength=K + 1)
        out.append({"prompt_id": f"p{i}", "completion_tokens": TOK, "spec_verify_ct": int(ver[i]),
                    "spec_correct_drafts_histogram": [int(x) for x in h]})
    return out


PIN = "ab" * 32
SUPPORT = {"tp": [2], "cases": [{"phase": "draft_extend", "width": 6, "q_per_req": Q},
                                {"phase": "draft_decode", "width": 1, "q_per_req": 1}]}


@pytest.fixture(autouse=True)
def _pinned(monkeypatch):
    """The prompt file pin (CONSTANTS DRAFT_ACCEPT_PROMPTS_SHA256 is null until the user's first run pins it)."""
    monkeypatch.setitem(DA.C, "DRAFT_ACCEPT_PROMPTS_SHA256", PIN)


def _census(tp=2, engaged=True, kernel_share=1.0, n=10 ** 6, bound=True, forwards=10 ** 6):
    return {"bound": bound, "ranks": {str(r): {"engaged": engaged, "draft_steps": n, "run_draft_forwards": forwards,
                                               "kernel_steps": int(round(n * kernel_share))} for r in range(tp)}}


def _prior(cs=None, sha=PIN):
    """A no_verdict at N = 800 whose A/A gate asked for the escalation (the only way to judge N = 3200)."""
    return {"schema": DA.SCHEMA + ".verdict", "verdict": DA.NV,
            "per_c": {str(c): {"c": c, "verdict": DA.NV, "N": N1, "prompts_sha256": sha, "aa": {"ok": False}}
                      for c in (cs or CK["DRAFT_ACCEPT_CONCURRENCY"])}}


def _spec(drf_p, n=N_ESC, aa_noise=0.0, drf_census=None, seed=0, cs=None):
    sp = _spec0(drf_p, n, aa_noise, drf_census, seed, cs)
    if n == N_ESC:
        sp["escalation_of"] = _prior()
    return sp


def _spec0(drf_p, n=N_ESC, aa_noise=0.0, drf_census=None, seed=0, cs=None):
    u = _difficulty(n)
    conc = {}
    for j, c in enumerate(cs if cs is not None else CK["DRAFT_ACCEPT_CONCURRENCY"]):
        s = 1000 * (seed + 1) + 10 * j
        conc[str(c)] = {"arms": {
            "REF": {"prompts_sha256": PIN, "requests": _arm(P0, u, s + 1), "census": _census(kernel_share=0)},
            "REF2": {"prompts_sha256": PIN, "requests": _arm(P0, u, s + 2, aa_noise), "census": _census(kernel_share=0)},
            "DRF": {"prompts_sha256": PIN, "requests": _arm(drf_p, u, s + 3),
                    "census": _census() if drf_census is None else drf_census}}}
    return {"schema": DA.SCHEMA, "num_draft_tokens": Q, "tp": 2, "support": SUPPORT, "concurrency": conc}


def _expected_A(p, u):
    pk = np.clip(p[None, :] * u[:, None], 0.0, 0.995)
    return float((1 + np.cumprod(pk, axis=1).sum(1)).mean())


def _scale_for_drop(drop, u):
    """f such that p * f gives an expected relative drop of A of ``drop`` (bisection, independent of the judge)."""
    a0 = _expected_A(P0, u)
    lo, hi = 0.5, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if 1 - _expected_A(P0 * mid, u) / a0 > drop:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@pytest.fixture(scope="module")
def no_drop():
    with pytest.MonkeyPatch.context() as mp:            # module scope: set up before the autouse pin
        mp.setitem(DA.C, "DRAFT_ACCEPT_PROMPTS_SHA256", PIN)
        return DA.judge(_spec(P0))


PROMPTS_PIN = "c1db05341dcf2f023f6c001f22e47e931c3bcfec615fa8ae54265e1c10acdee6"
PROMPTS_FILE = "/nfs/data/dev_ji/avo/monokernel_dev/_scratch/mk_skills/runs/draft/prompts/gsm8k_train_3200.jsonl"


def test_prompt_file_matches_the_pin():
    """The pinned prompt file (when this host has it): its bytes hash to the pin, 3200 lines, ids in file order."""
    import hashlib
    if not os.path.exists(PROMPTS_FILE):
        pytest.skip("prompt file not on this host")
    raw = open(PROMPTS_FILE, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == CK["DRAFT_ACCEPT_PROMPTS_SHA256"] == PROMPTS_PIN
    rows = [json.loads(x) for x in raw.decode().splitlines()]
    assert len(rows) == CK["DRAFT_ACCEPT_N_ESCALATE"] == 3200
    assert [r["id"] for r in rows] == [f"gsm8k_train_{i}" for i in range(3200)]
    assert all(isinstance(r["text"], str) and r["text"] for r in rows)


def test_constants_are_the_users_rule():
    """P1 with m = 1.0% (USER_DECISIONS 2026-12-23 23:21) and the design's numbers; the judge reads only these."""
    assert CK["DRAFT_ACCEPT_MARGIN_REL"] == 0.01 and CK["DRAFT_ACCEPT_ALPHA"] == 0.05
    assert (CK["DRAFT_ACCEPT_N"], CK["DRAFT_ACCEPT_N_ESCALATE"]) == (800, 3200)
    assert CK["DRAFT_ACCEPT_POS_MARGIN_ABS"] == 0.02 and CK["DRAFT_ACCEPT_AA_FRACTION"] == 0.5
    assert CK["DRAFT_ACCEPT_CONCURRENCY"] == [1, 4] and CK["DRAFT_ACCEPT_ENGAGED_MIN"] == 0.95
    # MKDRAFT3 item 6: the orchestrator's prompt set (first 3200 GSM8K TRAIN questions, chat template), pinned before
    # any run; provenance $S/runs/draft/prompts/gsm8k_train_3200.provenance.json
    assert CK["DRAFT_ACCEPT_PROMPTS_SHA256"] == PROMPTS_PIN
    assert DA._consts() == dict({k: v for k, v in CK.items() if k.startswith("DRAFT_ACCEPT_")},
                                DRAFT_ACCEPT_PROMPTS_SHA256=PIN)    # (this module's tests pin a synthetic file)


def test_no_drop_passes(no_drop):
    assert no_drop["verdict"] == DA.PASS, no_drop["problems"]
    for r in no_drop["per_c"].values():
        assert r["aa"]["ok"] and r["drf"]["ucb"] < 0.01 and all(p["ok"] for p in r["positions"])


def test_true_drop_of_1p5_percent_fails():
    u = _difficulty(N_ESC)
    f = _scale_for_drop(0.015, u)
    res = DA.judge(_spec(P0 * f))
    assert res["verdict"] == DA.FAIL, res["problems"]
    for r in res["per_c"].values():
        assert r["aa"]["ok"] and r["drf"]["D_hat"] > 0.01 and not r["drf"]["ok"]


def test_drop_below_margin_but_upper_bound_above_fails():
    """A true drop of 0.9% (< m) whose upper bound is not below m is FAIL: non-inferiority must be SHOWN."""
    u = _difficulty(N_ESC)
    res = DA.judge(_spec(P0 * _scale_for_drop(0.009, u)))
    assert res["verdict"] == DA.FAIL
    assert any("relative drop D" in p for p in res["problems"])


def test_seed_defect_at_deep_positions_fails_on_the_position_rule():
    """A seed defect lowers only chain position k = 5 (draft decode steps, k >= 2) by 5 points: diluted in A (the
    relative-drop bound alone stays below m), caught by the per-position rule."""
    p = P0.copy()
    p[4] -= 0.05
    res = DA.judge(_spec(p))
    assert res["verdict"] == DA.FAIL, res
    for r in res["per_c"].values():
        assert r["aa"]["ok"] and r["drf"]["ok"], "the relative-drop rule alone would PASS this defect"
        bad = [x["k"] for x in r["positions"] if not x["ok"]]
        assert bad == [5], r["positions"]


def test_noisy_aa_is_no_verdict_and_asks_for_the_escalated_n():
    res = DA.judge(_spec(P0, n=N1, aa_noise=0.05))
    assert res["verdict"] == DA.NV
    assert all(not r["aa"]["ok"] for r in res["per_c"].values())
    assert any(f"N = {N_ESC}" in p for p in res["problems"])
    assert all("drf" not in r for r in res["per_c"].values()), "DRF must not be judged when the gate fails"


def test_noisy_aa_at_escalated_n_stops():
    res = DA.judge(_spec(P0, n=N_ESC, aa_noise=0.05))
    assert res["verdict"] == DA.NV and any("report to the user" in p for p in res["problems"])


def test_aa_gate_is_two_sided():
    """REF2 accepting MORE than REF by ~1.5% (D_AA << 0) also fails the gate: the A/A says the arms are not
    comparable, whichever direction (the stricter reading of the gate, CONSTANTS.md DRAFT_ACCEPT_AA_FRACTION)."""
    u = _difficulty(N_ESC)
    f = _scale_for_drop(0.015, u)
    sp = _spec(P0)
    for j, blk in enumerate(sp["concurrency"].values()):
        blk["arms"]["REF"]["requests"] = _arm(P0 * f, u, 5000 + j)
        blk["arms"]["DRF"]["requests"] = _arm(P0 * f, u, 6000 + j)
    res = DA.judge(sp)
    assert res["verdict"] == DA.NV, res["problems"]
    for r in res["per_c"].values():
        assert r["aa"]["lcb"] < -0.005 and not r["aa"]["ok"] and "drf" not in r


def test_noisy_aa_never_turns_a_fail_into_pass():
    """With a failing gate a real 3% drop is no_verdict, never PASS (only a rerun may judge it)."""
    u = _difficulty(N1)
    res = DA.judge(_spec(P0 * _scale_for_drop(0.03, u), n=N1, aa_noise=0.05))
    assert res["verdict"] == DA.NV


@pytest.mark.parametrize("census,why", [
    ({"bound": True, "ranks": {"0": {"engaged": True, "draft_steps": 10 ** 6, "kernel_steps": 10 ** 6,
                                     "run_draft_forwards": 10 ** 6}}}, "not the TP group"),
    (_census(engaged=False), "no drafter engaged"),
    (_census(kernel_share=0.9), "frozen-shape draft steps"),
    (_census(n=0), "frozen-shape draft steps"),
])
def test_drafter_not_engaged_is_no_verdict(census, why):
    res = DA.judge(_spec(P0, drf_census=census, cs=[1, 4]))
    assert res["verdict"] == DA.NV and any(why in p for p in res["problems"]), res["problems"]


@pytest.mark.parametrize("arm", ["DRF", "REF", "REF2"])
def test_missing_census_of_any_arm_is_no_verdict(arm):
    """Review M2: every arm needs its census (a REF running the kernel unseen would make DRF match it)."""
    sp = _spec(P0, n=N1)
    for blk in sp["concurrency"].values():
        blk["arms"][arm].pop("census")
    res = DA.judge(sp)
    assert res["verdict"] == DA.NV and any(f"{arm}: no census" in p for p in res["problems"])


@pytest.mark.parametrize("cen,why", [
    (_census(bound=False), "not bound to this run"),
    (_census(forwards=10), "does not cover this run"),
    (_census(n=10, kernel_share=2.0), "kernel steps of"),
])
def test_unbound_or_short_census_is_no_verdict(cen, why):
    """Review M2: a census from another launch, or one that saw fewer draft forwards than the run's verify steps / c."""
    res = DA.judge(_spec(P0, n=N1, drf_census=cen))
    assert res["verdict"] == DA.NV and any(why in p for p in res["problems"]), res["problems"]


def test_tp_must_be_the_support_tp():
    """Review M1: tp 1 on a TP2 drafter (rank 1 unchecked) is refused; the census rank set is checked too."""
    sp = _spec(P0, n=N1)
    sp["tp"] = 1
    res = DA.judge(sp)
    assert res["verdict"] == DA.REFUSED and "support.json" in res["problems"][0]
    sp = _spec(P0, n=N1)
    sp["support"] = dict(SUPPORT, tp=[1])
    sp["tp"] = 1                                                   # census still shows ranks 0 and 1
    res = DA.judge(sp)
    assert res["verdict"] == DA.NV and any("not the TP group" in p for p in res["problems"])


def test_prompts_must_be_pinned(monkeypatch):
    """Review M3: the prompt file's sha256 is pinned before the first run; null refuses, another file refuses."""
    monkeypatch.setitem(DA.C, "DRAFT_ACCEPT_PROMPTS_SHA256", None)
    assert DA.judge(_spec(P0, n=N1))["verdict"] == DA.REFUSED
    monkeypatch.setitem(DA.C, "DRAFT_ACCEPT_PROMPTS_SHA256", "cd" * 32)
    res = DA.judge(_spec(P0, n=N1))
    assert res["verdict"] == DA.REFUSED and "pinned" in res["problems"][0]


@pytest.mark.parametrize("prior", [None, "fail", "aa_ok", "other_sha", "n3200"])
def test_escalated_n_only_after_an_aa_no_verdict(prior):
    """Review M3: N = 3200 is the ONE escalation after a no_verdict A/A gate at N = 800 (never a rerun of a FAIL)."""
    sp = _spec0(P0, n=N_ESC, cs=[1, 4])
    pr = _prior()
    if prior == "fail":
        pr["verdict"] = DA.FAIL
    elif prior == "aa_ok":
        pr["per_c"]["1"]["aa"]["ok"] = True
    elif prior == "other_sha":
        pr = _prior(sha="ef" * 32)
    elif prior == "n3200":
        pr["per_c"]["4"]["N"] = N_ESC
    if prior is not None:
        sp["escalation_of"] = pr
    res = DA.judge(sp)
    assert res["verdict"] == DA.REFUSED and "escalation" in res["problems"][0], res["problems"]


def test_ref_arm_with_kernel_steps_is_no_verdict():
    sp = _spec(P0, n=N1)
    sp["concurrency"]["1"]["arms"]["REF"]["census"] = _census(kernel_share=0.5)
    res = DA.judge(sp)
    assert res["verdict"] == DA.NV and any("must be native" in p for p in res["problems"])


def test_one_concurrency_missing_is_no_verdict(no_drop):
    sp = _spec(P0, cs=[1])
    res = DA.judge(sp)
    assert res["verdict"] == DA.NV and res["per_c"]["1"]["verdict"] == DA.PASS
    assert res["per_c"]["4"]["problems"] == ["c=4: not run"]


def test_a_fail_at_one_concurrency_fails_the_whole():
    u = _difficulty(N_ESC)
    sp = _spec(P0, cs=[1])
    bad = _spec(P0 * _scale_for_drop(0.02, u), cs=[4], seed=3)
    sp["concurrency"]["4"] = bad["concurrency"]["4"]
    res = DA.judge(sp)
    assert res["verdict"] == DA.FAIL and res["per_c"]["1"]["verdict"] == DA.PASS


@pytest.mark.parametrize("mut,why", [
    (lambda s: s.update(schema="x"), "schema"),
    (lambda s: s["concurrency"]["1"]["arms"]["DRF"]["requests"].pop(), "prompts differ"),
    (lambda s: s["concurrency"]["1"]["arms"]["DRF"].update(prompts_sha256="cd" * 32), "sha256"),
    (lambda s: s.pop("support"), "support.json"),
    (lambda s: s["concurrency"]["1"]["arms"]["REF2"]["requests"][0].update(completion_tokens=200), "exactly"),
    (lambda s: s["concurrency"]["1"]["arms"]["REF"]["requests"][0]["spec_correct_drafts_histogram"].append(3),
     "does not add up"),
    (lambda s: s["concurrency"].update({"8": s["concurrency"]["1"]}), "not part of the protocol"),
    (lambda s: s["concurrency"]["1"]["arms"].pop("REF2"), "arms"),
    (lambda s: s.update(num_draft_tokens=1), "num_draft_tokens"),
])
def test_malformed_input_is_refused(mut, why):
    sp = _spec(P0, n=N1)
    mut(sp)
    res = DA.judge(sp)
    assert res["verdict"] == DA.REFUSED and why in res["problems"][0], res["problems"]


def test_wrong_n_is_refused():
    sp = _spec(P0, n=400, cs=[1, 4])
    res = DA.judge(sp)
    assert res["verdict"] == DA.REFUSED and "prompts" in res["problems"][0]


def test_input_cannot_change_a_constant():
    sp = _spec(P0, n=N1)
    sp["constants"] = {"DRAFT_ACCEPT_MARGIN_REL": 0.5}
    sp["DRAFT_ACCEPT_MARGIN_REL"] = 0.5
    for blk in sp["concurrency"].values():
        blk["margin"] = 0.5
    res = DA.judge(sp)
    assert res["constants"]["DRAFT_ACCEPT_MARGIN_REL"] == 0.01
    for r in res["per_c"].values():
        assert r.get("drf", {}).get("margin", 0.01) == 0.01


def test_deterministic(no_drop):
    again = DA.judge(_spec(P0))
    assert json.dumps(again, sort_keys=True) == json.dumps(no_drop, sort_keys=True)


def test_cli_exit_codes(tmp_path):
    """The CLI reads the real CONSTANTS (MKDRAFT3: the pinned GSM8K train file): records of another prompt file ->
    exit 3 refused, never a verdict."""
    sp = _spec(P0, n=N1)
    f = tmp_path / "r.json"
    f.write_text(json.dumps(sp))
    out = tmp_path / "v.json"
    p = subprocess.run([sys.executable, "-B", os.path.join(JUDGE, "draft_accept.py"), "judge", str(f), "--out",
                        str(out)], capture_output=True, text=True)
    assert p.returncode == 3, p.stderr
    v = json.loads(out.read_text())
    assert v["verdict"] == DA.REFUSED and f"is not the pinned {PROMPTS_PIN}" in v["problems"][0]
    f.write_text(json.dumps({"schema": "nope"}))
    p = subprocess.run([sys.executable, "-B", os.path.join(JUDGE, "draft_accept.py"), "judge", str(f)],
                       capture_output=True, text=True)
    assert p.returncode == 3
    assert DA.EXIT == {DA.PASS: 0, DA.FAIL: 1, DA.NV: 2, DA.REFUSED: 3}
