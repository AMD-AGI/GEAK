"""F-T6c-1: the frozen task a later Contract starts from (``_pre_contract/``).

Seen on GPU (fc_test_v3 T6c): a csa architect strengthened the drop_attention_sink control
(controls/drop_attention_sink/mk_adapter.py + its controls.json `bug` text) as the role allows, and only
then ran ``calibrate --write``, which kept ``_pre_contract/`` for the first time -- with the strengthened
control in it. ``freeze_layer.py collect --fresh-contract`` then handed the next Contract that control as
if Freeze had made it; the adapter file itself was never kept at all.

Fixed: every contract_stage command that takes --task keeps ``_pre_contract/`` first (meta.json + the
whole controls/ tree + a manifest), and fresh_contract restores the tree and removes files a Contract
added there.
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import contract_stage as CS  # noqa: E402
import freeze_layer as FL  # noqa: E402

FROZEN_ADAPTER = "def apply(layer):\n    layer.attn.attn_sink.zero_()\n"
STRONG_ADAPTER = "def apply(layer):\n    layer.attn.attn_sink.fill_(16.0)\n"


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def _read(path):
    with open(path) as f:
        return f.read()


class _Task(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="pre_contract_")
        self.ev = os.path.join(self.root, "eval")
        self.task = os.path.join(self.ev, "layers", "m_attn_task")
        os.makedirs(os.path.join(self.task, "controls"))
        self.meta = {"layer_kind": "attn", "tol": 0.02, "numerics": {"negative_controls": {}},
                     "ut_mode": "lite", "input_source": "prefix"}
        CS._write_json(os.path.join(self.task, "meta.json"), self.meta)
        self.specs = {"drop_attention_sink": {"checks": ["eager", "sequence"], "bug": "attn_sink zeroed"},
                      "scale_norm": {"checks": ["eager"], "bug": "norm weight x1.5"}}
        CS._write_json(os.path.join(self.task, "controls", "controls.json"), self.specs)
        _write(os.path.join(self.task, "controls", "drop_attention_sink", "mk_adapter.py"), FROZEN_ADAPTER)
        _write(os.path.join(self.task, "controls", "scale_norm", "mk_adapter.py"), "def apply(l):\n    pass\n")
        self.frozen = {rel: _read(os.path.join(self.task, rel)) for rel in
                       ("meta.json", "controls/controls.json", "controls/drop_attention_sink/mk_adapter.py",
                        "controls/scale_norm/mk_adapter.py")}

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def pre(self, *rel):
        return os.path.join(self.task, CS.PRE_CONTRACT_DIR, *rel)

    def strengthen_and_calibrate(self):
        """What the architect did in T6c: strengthen a control, then calibrate --write changes meta."""
        _write(os.path.join(self.task, "controls", "drop_attention_sink", "mk_adapter.py"), STRONG_ADAPTER)
        specs = dict(self.specs, drop_attention_sink={"checks": ["eager", "sequence"], "bug": "attn_sink = 16.0"})
        CS._write_json(os.path.join(self.task, "controls", "controls.json"), specs)
        _write(os.path.join(self.task, "controls", "drop_attention_sink", "notes.txt"), "strengthened\n")
        os.makedirs(os.path.join(self.task, "controls", "scale_norm", "__pycache__"))
        _write(os.path.join(self.task, "controls", "scale_norm", "__pycache__", "mk_adapter.cpython-312.pyc"), "x")
        CS._save_pre_contract(self.task)       # what calibrate --write does before it writes
        CS._write_json(os.path.join(self.task, "meta.json"),
                       dict(self.meta, tol=0.3, numerics={"layer_tol": 0.3, "negative_controls": {}}))


class SnapshotBeforeTheContractChangesAnything(_Task):
    def test_the_first_command_keeps_the_frozen_controls_tree(self):
        with mock.patch.object(CS, "cmd_inspect", return_value={}):
            self.assertEqual(CS.main(["inspect", "--task", self.task]), 0)
        self.strengthen_and_calibrate()
        for rel, text in self.frozen.items():
            self.assertEqual(_read(self.pre(rel)), text, rel)
        man = json.load(open(self.pre(CS.PRE_CONTRACT_MANIFEST)))
        self.assertEqual(sorted(man["files"]), sorted(self.frozen))
        self.assertEqual(man["trees"], ["controls"])

    def test_check_refs_keeps_it_too(self):
        r = {"checks": {}, "layer": None, "problems": [], "ok": True}
        with mock.patch.object(CS, "cmd_check_refs", return_value=r):
            CS.main(["check-refs", "--task", self.task, "--contract", self.root])
        self.assertEqual(_read(self.pre("controls", "drop_attention_sink", "mk_adapter.py")), FROZEN_ADAPTER)

    def test_kept_once_and_never_for_a_calibrated_task(self):
        with mock.patch.object(CS, "cmd_inspect", return_value={}):
            CS.main(["inspect", "--task", self.task])
            self.strengthen_and_calibrate()
            CS.main(["inspect", "--task", self.task])
        self.assertEqual(_read(self.pre("controls", "drop_attention_sink", "mk_adapter.py")), FROZEN_ADAPTER)
        other = os.path.join(self.ev, "layers", "calibrated_task")
        os.makedirs(os.path.join(other, "controls"))
        CS._write_json(os.path.join(other, "meta.json"), {"tol": 0.3, "numerics": {"layer_tol": 0.3},
                                                          "ut_mode": "lite", "input_source": "prefix"})
        self.assertFalse(CS._save_pre_contract(other))
        self.assertFalse(os.path.exists(os.path.join(other, CS.PRE_CONTRACT_DIR)))

    def test_pycache_is_not_kept(self):
        os.makedirs(os.path.join(self.task, "controls", "scale_norm", "__pycache__"))
        _write(os.path.join(self.task, "controls", "scale_norm", "__pycache__", "a.pyc"), "x")
        self.assertTrue(CS._save_pre_contract(self.task))
        self.assertFalse(os.path.exists(self.pre("controls", "scale_norm", "__pycache__")))


class SnapshotIsSafe(_Task):
    def test_not_kept_while_an_interrupted_calibrate_backup_is_there(self):
        """Review: meta may then be a margin run's (tol = 3 x layer_tol, no layer_tol): not the frozen one."""
        CS._backup(self.task)
        CS._write_json(os.path.join(self.task, "meta.json"), dict(self.meta, tol=0.9))
        with mock.patch.object(CS, "cmd_inspect", return_value={}):
            CS.main(["inspect", "--task", self.task])
        self.assertFalse(os.path.exists(self.pre()))

    def test_an_unreadable_entry_only_warns_and_leaves_no_partial_dir(self):
        """Review: a dangling link is skipped; a copy error must not crash calibrate --write."""
        os.symlink(os.path.join(self.root, "nowhere"), os.path.join(self.task, "controls", "scale_norm", "dang.py"))
        self.assertTrue(CS._save_pre_contract(self.task))
        self.assertNotIn("controls/scale_norm/dang.py", json.load(open(self.pre(CS.PRE_CONTRACT_MANIFEST)))["files"])
        shutil.rmtree(self.pre())
        with mock.patch.object(CS.shutil, "copy2", side_effect=PermissionError("denied")):
            self.assertFalse(CS._save_pre_contract(self.task))
        self.assertFalse(os.path.exists(self.pre()) or os.path.exists(self.pre() + ".tmp"))


class FreshContractRestoresTheFrozenControls(_Task):
    def test_strengthened_control_is_undone_and_added_files_removed(self):
        with mock.patch.object(CS, "cmd_inspect", return_value={}):
            CS.main(["inspect", "--task", self.task])
        self.strengthen_and_calibrate()
        os.makedirs(os.path.join(self.ev, "contracts", "attn"))
        done = FL.fresh_contract(self.ev, "attn", self.task, "20261117_000000")
        for rel, text in self.frozen.items():
            self.assertEqual(_read(os.path.join(self.task, rel)), text, rel)
        self.assertFalse(os.path.exists(os.path.join(self.task, "controls", "drop_attention_sink", "notes.txt")))
        self.assertFalse(os.path.exists(os.path.join(
            self.task, "controls", "scale_norm", "__pycache__", "mk_adapter.cpython-312.pyc")))
        self.assertTrue(any("controls/ file" in d for d in done), done)

    def test_an_older_snapshot_without_a_manifest_says_what_it_cannot_undo(self):
        pre = self.pre()
        os.makedirs(os.path.join(pre, "controls"))
        shutil.copy2(os.path.join(self.task, "meta.json"), os.path.join(pre, "meta.json"))
        shutil.copy2(os.path.join(self.task, "controls", "controls.json"), os.path.join(pre, "controls", "controls.json"))
        _write(os.path.join(self.task, "controls", "drop_attention_sink", "mk_adapter.py"), STRONG_ADAPTER)
        CS._write_json(os.path.join(self.task, "meta.json"), dict(self.meta, numerics={"layer_tol": 0.3}))
        done = FL.fresh_contract(self.ev, "attn", self.task, "20261117_000000")
        self.assertEqual(_read(os.path.join(self.task, "meta.json")), self.frozen["meta.json"])
        self.assertEqual(_read(os.path.join(self.task, "controls", "drop_attention_sink", "mk_adapter.py")),
                         STRONG_ADAPTER)
        self.assertTrue(any("not restored" in d for d in done), done)

    def test_a_control_dir_the_contract_added_is_removed(self):
        """Review: an empty added dir (a new control, __pycache__) would count as a control for verify_freeze."""
        with mock.patch.object(CS, "cmd_inspect", return_value={}):
            CS.main(["inspect", "--task", self.task])
        _write(os.path.join(self.task, "controls", "sink_x8", "mk_adapter.py"), STRONG_ADAPTER)
        _write(os.path.join(self.task, "controls", "sink_x8", "__pycache__", "mk_adapter.cpython-312.pyc"), "x")
        _write(os.path.join(self.task, "controls", "scale_norm", "__pycache__", "mk_adapter.cpython-312.pyc"), "x")
        FL.fresh_contract(self.ev, "attn", self.task, "20261117_000000")
        self.assertEqual(sorted(os.listdir(os.path.join(self.task, "controls"))),
                         ["controls.json", "drop_attention_sink", "scale_norm"])
        self.assertEqual(os.listdir(os.path.join(self.task, "controls", "scale_norm")), ["mk_adapter.py"])

    def test_constants_agree(self):
        self.assertEqual((FL.PRE_CONTRACT_DIR, FL.PRE_CONTRACT_MANIFEST),
                         (CS.PRE_CONTRACT_DIR, CS.PRE_CONTRACT_MANIFEST))


if __name__ == "__main__":
    unittest.main()
