"""CONSTANTS.json == CONSTANTS.md (numbers written once) and every key is read by some judge file."""
import json
import os

JUDGE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "judge")


def test_constants_json_equals_md():
    c = json.load(open(os.path.join(JUDGE, "CONSTANTS.json")))
    md = open(os.path.join(JUDGE, "CONSTANTS.md")).read()
    for k, v in c.items():
        if k.startswith("_") or k == "schema":
            continue
        assert f"| `{k}` | `{json.dumps(v)}` |" in md, k


def test_constants_used():
    c = json.load(open(os.path.join(JUDGE, "CONSTANTS.json")))
    src = "".join(open(os.path.join(JUDGE, f)).read() for f in os.listdir(JUDGE) if f.endswith(".py"))
    # read by method tools / the CLI, not by a judge gate (OLD generate-step numbers); NOISE_PRECHECK: OPEN (option
    # validated by S11, not applied in S1)
    method_side = {"PLAN_SCALE", "SINK_DROP_LOGIT", "INC_MAX", "RESAMPLE_SIGMA", "CONTROL_SET",
                   "NOISE_PRECHECK_PEAK_OVER_FLOOR"}
    unused = [k for k in c if not k.startswith("_") and k != "schema" and k not in src and k not in method_side]
    assert not unused, f"constants no judge file reads: {unused}"
