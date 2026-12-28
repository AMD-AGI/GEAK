"""layer/examples/tools/aiter_repro_combos.json (MKSLIM3-T4): the deterministic-reference combo table moved out of
layer-contract tools/aiter_env.py. Every row is version-labelled, and the data equals OLD aiter_env.REPRO_COMBOS /
U3_WHEN (read from git; skipped without history)."""
import json
import os
import subprocess

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(LAYER, "..", "..", "..", "..", ".."))
TABLE = os.path.join(LAYER, "examples", "tools", "aiter_repro_combos.json")
OLD = ("044c6464", "kernel_workflow/layer/scripts/aiter_env.py")
MOVED_FROM = ("c3832199", "kernel_workflow/layer_author/skills/layer-contract/tools/aiter_env.py")


def _load():
    with open(TABLE) as fh:
        return json.load(fh)


def _git_module(rev, rel):
    try:
        src = subprocess.run(["git", "-C", REPO, "show", f"{rev}:{rel}"], check=True, capture_output=True,
                             text=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        pytest.skip(f"{rev}:{rel} not readable ({e})")
    ns = {"__name__": "aiter_env_at_" + rev}
    exec(compile(src, f"{rev}:{rel}", "exec"), ns)     # stdlib-only module; defines tables and functions
    return ns


def test_rows_are_version_labelled():
    t = _load()
    for k in ("_what", "_written_for", "_source", "_match", "_rederive", "rows", "u3_rules"):
        assert k in t, k
    keys = [r["key"] for r in t["rows"]]
    assert len(keys) == len(set(keys))
    for r in t["rows"]:
        assert r["written_for"].strip() and r["evidence"].strip(), r["key"]
        assert r["framework"] in ("sglang", "vllm") and r["model_types"] and r["suggest_env"], r["key"]


@pytest.mark.parametrize("rev_rel", [OLD, MOVED_FROM], ids=["old_044c6464", "moved_from_c3832199"])
def test_table_equals_source(rev_rel):
    ns = _git_module(*rev_rel)
    t = _load()
    want = {}
    for fw, rows in ns["REPRO_COMBOS"].items():
        for i, row in enumerate(rows):
            mts, quant, suggest, evidence = row[:4]
            ex = dict(row[4]) if len(row) > 4 else {}
            want[(fw, i)] = {"key": ns["combo_key"](fw, i, ex), "model_types": list(mts), "quant": quant,
                             "suggest_env": suggest, "evidence": evidence,
                             "architectures": list(ex.get("architectures") or []), "gfx": list(ex.get("gfx") or []),
                             "drop_flags": list(ex.get("drop_flags") or []),
                             "serve_flags": list(ex.get("serve_flags") or []), "u3": ex.get("u3", True)}
    got = {(r["framework"], r["index"]): {k: r[k] for k in want[(r["framework"], r["index"])]} for r in t["rows"]}
    assert got == want
    assert t["u3_rules"] == json.loads(json.dumps(ns["U3_WHEN"]))
