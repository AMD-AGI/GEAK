"""CPU test (T6c2 A2): the stub ref_stages.py tells the architect how to judge an unordered index set.

On a kind whose meta.json declares ``index_sets`` (Freeze, layer_capture.index_set_declaration), the stub
emitter writes ``INDEX_SETS`` and, in the docstring of the stage that runs the writer, the rule: the
selection is a SET, the capture keeps the native rows per step (``L.native_index_rows``), the kernel's NaN
handling is modelled first, ``L.topk_ties(native_ids=)`` adopts only ties / NaN entries and counts them.
Without ``index_sets`` the stub is byte-identical to before (MiMo / Qwen never reach the stub at all).
"""

import json
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))
sys.path.insert(0, _HERE)

import contract_draft as CD  # noqa: E402
from test_contract_draft_stream_sparse import KV3, _Base  # noqa: E402

DECL = {"topk_indices_buffer": {"rule": "sorted_rows_negative_last", "writers": ["attn.indexer.indexer_op"],
                                "width": 512}}


class StubIndexSetTest(_Base):
    def _draft(self, kind, decl):
        t, _ = self.facts(kind, kv_extra=KV3)
        if decl is not None:
            mp = os.path.join(t, "meta.json")
            meta = json.load(open(mp))
            meta["index_sets"] = decl
            json.dump(meta, open(mp, "w"))
        out = os.path.join(self.d, f"contract{self.n}")
        with mock.patch.dict(os.environ, {"MK_VLLM_SRC": os.path.join(self.d, f"t{self.n}", "src")}):
            r = CD.draft(t, out)
        self.assertTrue(r["ok"], r["report"]["problems"])
        self.out = out
        return open(os.path.join(out, "ref_stages.py")).read()

    def test_index_set_rule_in_the_writer_stage(self):
        text = self._draft("csa_hash", DECL)
        ns = {"__file__": os.path.join(self.out, "ref_stages.py")}
        sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))
        try:
            exec(compile(text, "ref_stages.py", "exec"), ns)
        finally:
            sys.path.pop(0)
        self.assertEqual(ns["INDEX_SETS"], DECL)
        doc = ns["attn"].__doc__
        for key in ("index set 'topk_indices_buffer'", "unordered SET", "L.native_index_rows(S.extra(r, i), "
                    "'topk_indices_buffer')", "relu_nan=", "native_ids=", "adopted", "never return the native rows"):
            self.assertIn(key, " ".join(doc.split()), key)
        for sid in ("hc_attn", "router", "experts_ar"):                       # only the writer's stage
            self.assertNotIn("index set 'topk_indices_buffer'", ns[sid].__doc__ or "", sid)

    def test_no_declaration_no_change(self):
        a = self._draft("csa_hash", None)
        b = self._draft("csa_hash", {})
        self.assertNotIn("INDEX_SETS", a)
        self.assertNotIn("index set 'topk_indices_buffer'", a)
        strip = [ln for ln in a.splitlines() if "recipes" not in ln]
        self.assertEqual(strip, [ln for ln in b.splitlines() if "recipes" not in ln])

    def test_owner_by_module_prefix(self):
        stages = [{"id": "hc_attn", "weights": ["hc.attn_fn"]},
                  {"id": "attn", "weights": ["attn.indexer.wq_b.weight", "attn.wo_b.weight"]},
                  {"id": "router", "weights": ["ffn.gate.weight"]}]
        self.assertEqual(CD._index_set_owners(DECL, stages), {"topk_indices_buffer": ["attn"]})
        self.assertEqual(CD._index_set_owners({"b": {"writers": ["zz.op"]}}, stages), {"b": []})


if __name__ == "__main__":
    unittest.main()
