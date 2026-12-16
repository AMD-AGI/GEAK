"""Identity guard (task book invariant 2): the Contract draft of T1's 3 MiMo tasks and T4's Qwen3-MoE task is
byte-identical to the pre-T6 fixtures (stages.json, draft_stages.json, ref_stages.py, native_sources.json,
draft_report.json). Skipped when the frozen tasks / fixtures are not on disk. The tasks are only read; the
draft is written into a temp dir. Script form: $MK_DEV_DATA/fc_test_v3/T6/c_work/identity/run_identity.sh.

O2-G (the GQA seed fixed): the GQA drafts change by design in exactly these places, and only there:
ref_stages.py is the runnable draft instead of the seed (whose LAYER returned a placeholder zero branch), the
stages' and the composed / layer numerics are derived instead of placeholders, and draft_report.json gains
``ref_emit``. Everything else stays byte-identical: native_sources.json; stages.json / draft_stages.json with
every ``numerics`` removed; draft_report.json without ``ref_emit``."""

import filecmp
import json
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import contract_draft as CD  # noqa: E402

_DEV = os.environ.get("MK_DEV_DATA", "")   # dev-only data root (replaces <dev>); tests needing it skip when unset
SCR = os.path.join(_DEV, "fc_test_v3")
FIX = os.path.join(SCR, "T6", "a_draft_identity")
TASKS = {
    "mimo_v26_flash_mopd_dense_full_tp4_task": os.path.join(SCR, "T1/run/mono_MiMo-V2.6-Flash-MOPD_20261116_031847/layers"),
    "mimo_v26_flash_mopd_moe_full_tp4_task": os.path.join(SCR, "T1/run/mono_MiMo-V2.6-Flash-MOPD_20261116_031847/layers"),
    "mimo_v26_flash_mopd_moe_swa_tp4_task": os.path.join(SCR, "T1/run/mono_MiMo-V2.6-Flash-MOPD_20261116_031847/layers"),
    "Qwen3-30B-A3B-Base_moe_full_tp4_task": os.path.join(SCR, "T4/run/mono_Qwen3-30B-A3B-Base_20261116_102055/layers"),
}
FILES = ("stages.json", "draft_stages.json", "ref_stages.py", "native_sources.json", "draft_report.json")
SAME = ("native_sources.json",)


# OT integration (A3 R6): moe_experts requires the gate / up rounding points of mxfp4 weights, so the aiter W4A16
# table states them (gu_fmt '' / gate_act_fmt '': the activation runs on the fp32 accumulator). The MiMo MoE drafts
# change by exactly these two op_params of the experts_ar template (and "gu_fmt" in its resolve note's unverified
# list, the table's swiglu fact being one_model); nothing else. The pre-T6 fixtures are read-only, so the delta is
# asserted here, exactly.
R6_OP_PARAMS = {"gu_fmt": "", "gate_act_fmt": ""}


def _no_numerics(path, r6=False):
    s = json.load(open(path))
    s.pop("numerics", None)
    for st in s.get("stages") or []:
        st.pop("numerics", None)
        t = st.get("template") or {}
        if r6 and t.get("op") == "moe_experts" and t.get("backend") == "vllm/aiter_w4a16_moe":
            op = t.get("op_params") or {}
            for k, v in R6_OP_PARAMS.items():
                assert op.get(k, "absent") == v, (k, op.get(k, "absent"))
                del op[k]
    return s


def _no_ref_emit(path, r6=False):
    r = json.load(open(path))
    r.pop("ref_emit", None)
    if r6:
        for n in r.get("resolve_notes") or []:
            if n.get("op") == "moe_experts" and n.get("backend") == "vllm/aiter_w4a16_moe":
                assert "gu_fmt" in n.get("unverified", []), n
                n["unverified"].remove("gu_fmt")
    return r


def _have(name):
    return (bool(_DEV) and os.path.isfile(os.path.join(TASKS[name], name, "meta.json"))
            and all(os.path.isfile(os.path.join(FIX, f"{name}_pre", f)) for f in FILES))


class DraftIdentityTest(unittest.TestCase):
    def test_mimo_qwen_drafts_byte_identical(self):
        ran = 0
        for name in TASKS:
            if not _have(name):
                continue
            ran += 1
            with self.subTest(task=name), tempfile.TemporaryDirectory() as out:
                CD.draft(os.path.join(TASKS[name], name), out)
                pre = os.path.join(FIX, f"{name}_pre")
                for f in SAME:
                    self.assertTrue(filecmp.cmp(os.path.join(out, f), os.path.join(pre, f), shallow=False),
                                    f"{name}: {f} differs from the pre-T6 draft")
                for f in ("stages.json", "draft_stages.json"):
                    self.assertEqual(_no_numerics(os.path.join(out, f), r6=True), _no_numerics(os.path.join(pre, f)),
                                     f"{name}: {f} differs from the pre-T6 draft outside the numerics")
                self.assertEqual(_no_ref_emit(os.path.join(out, "draft_report.json"), r6=True),
                                 _no_ref_emit(os.path.join(pre, "draft_report.json")),
                                 f"{name}: draft_report.json differs from the pre-T6 draft outside ref_emit")
                # O2-G: the runnable draft replaces the seed, with derived numerics
                ref = open(os.path.join(out, "ref_stages.py")).read()
                rep = json.load(open(os.path.join(out, "draft_report.json")))
                st = json.load(open(os.path.join(out, "stages.json")))
                self.assertEqual(rep["ref_emit"]["layer"], "runnable", name)
                self.assertEqual(rep["ref_emit"]["stubs"], {}, name)
                self.assertIn("STAGE_IO = {", ref)
                self.assertNotIn("placeholder zeros", ref)
                self.assertNotIn("NotImplementedError(", ref.split("# ---- STAGE_IO")[0])
                self.assertNotEqual(st["numerics"]["layer_derived"], 1.0)
                self.assertFalse(any("draft placeholder" in " ".join(v.get("derivation") or [])
                                     for k, v in st["numerics"].items() if isinstance(v, dict)), name)
        if not ran:
            self.skipTest("MiMo / Qwen frozen tasks or draft fixtures not on disk (MK_DEV_DATA)")


if __name__ == "__main__":
    unittest.main()
