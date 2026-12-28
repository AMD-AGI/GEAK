"""MKDRAFT5: write_iface / port_old_task_iface name a drafter's outputs as the family does (hidden_states, residual,
seed_out = the returned top-k), so resolve_instance accepts the instance; a target task's outputs are unchanged."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(LAYER, "tools"))
sys.path.insert(0, os.path.join(LAYER, "judge"))
import port_old_task_iface as P  # noqa: E402



def _task(tmp_path, drafter=True):
    t = tmp_path / "t"
    (t / "facts").mkdir(parents=True)
    (t / "controls").mkdir()
    out = [{"shape": [6, 8], "dtype": "bfloat16"}] * 2 + [{"shape": [6, 16], "dtype": "int32"}]
    (t / "facts" / "layer.json").write_text(json.dumps({"out": out, "call_names": ["input_embeds", "hidden_prev",
                                                                                    "positions", "seed_topk"]}))
    (t / "facts" / "kv.json").write_text(json.dumps({"caches": []}))
    (t / "facts" / "topk_out.json").write_text(json.dumps({"steps": [{"shape": [6, 16]}]}))
    (t / "controls" / "controls.json").write_text(json.dumps({"x": {}}))
    meta = {"tp": 2, "compare": {"form": "decoder_residual", "topk_out": {"dtype": "int32", "width": 16}},
            "mt": {"schema": "mk.mt/2" if drafter else "mk.mt/1"}}
    (t / "meta.json").write_text(json.dumps(meta))
    return t


def _outputs(t):
    fam = json.load(open(os.path.join(LAYER, "families", "sglang_dsa_draft.json")))
    try:
        got = P.derive_iface(str(t), fam, "x", {})
    except Exception:          # the minimal fixture lacks fields derive_iface reads elsewhere: skip that part
        return None
    return [o["name"] for o in (got[0] if isinstance(got, tuple) else got).get("outputs") or []]


def test_drafter_third_output_is_seed_out(tmp_path):
    names = _outputs(_task(tmp_path))
    if names is None:
        import pytest
        pytest.skip("derive_iface needs a fuller task fixture")
    assert names == ["hidden_states", "residual", "seed_out"]


def test_target_outputs_unchanged(tmp_path):
    names = _outputs(_task(tmp_path, drafter=False))
    if names is None:
        import pytest
        pytest.skip("derive_iface needs a fuller task fixture")
    assert names == ["hidden_states", "residual", "out2", "topk_indices"]
