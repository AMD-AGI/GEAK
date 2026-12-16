"""CPU tests: stage_scaffold hands the Contract draft's V1 version_mismatch to stage_templates.match."""

import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import stage_scaffold as SS  # noqa: E402

VM = [{"table": "vllm/TRITON_ATTN_DIFFKV", "op": "rope_kv", "stages": ["qk_rope"]}]


class DraftVersionMismatchTest(unittest.TestCase):
    def setUp(self):
        self.c = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.c)

    def write(self, rep):
        with open(os.path.join(self.c, "draft_report.json"), "w") as fh:
            json.dump(rep, fh)

    def test_reads_the_list_or_none(self):
        self.assertIsNone(SS.draft_version_mismatch(self.c))               # no draft report
        self.write({"recipes": []})
        self.assertIsNone(SS.draft_version_mismatch(self.c))               # aligned draft: no key
        self.write({"version_mismatch": []})
        self.assertIsNone(SS.draft_version_mismatch(self.c))
        self.write({"version_mismatch": VM})
        self.assertEqual(SS.draft_version_mismatch(self.c), VM)

    def test_set_template_passes_it_only_when_present(self):
        ST = SS._import("stage_templates")
        calls = []

        def match(st, ospec, meta, **kw):
            calls.append(kw)
            return None
        ospec = {"authoring": "/t/AUTHORING.md", "rules": []}
        with mock.patch.object(ST, "match", match):
            a = SS.set_template(dict(ospec), {"id": "x"}, {})
            b = SS.set_template(dict(ospec), {"id": "x"}, {}, version_mismatch=None)
            SS.set_template(dict(ospec), {"id": "x"}, {}, version_mismatch=VM)
        self.assertEqual(calls, [{}, {}, {"version_mismatch": VM}])
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
