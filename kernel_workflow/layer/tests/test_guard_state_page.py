"""fuse_gate.guard_doc on a Mamba-style state cache recorded in the legacy flat form (Qwen3.5 gdn_moe, TP4): the page
[1, 1, C] is one entry per block, so the spec's tokens_per_entry is the block size and the guard admits the served
raw page view; other pages / dtypes are still refused; a paged cache's spec is unchanged."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_mk_guard import FG, G, VLLM_FW, FakeT, DSV4_CACHES, _w  # noqa: E402

STATE = {"key": "language_model.model.layers.1.linear_attn", "path": "linear_attn", "legacy": True,
         "registered_by_prefix": True, "block_size": 33032, "tokens_per_entry": 1, "entries_per_block": 33032,
         "page_shape": [1, 1, 536576], "page_dtype": "int8", "kv_cache_dtype": "torch.int8",
         "value_format": "bytes:int8", "spec": None, "cls": None}


def _doc(caches):
    d = tempfile.mkdtemp()
    _w(os.path.join(d, "meta.json"), {"framework": VLLM_FW})
    _w(os.path.join(d, "facts", "kv.json"), {"caches": caches})
    return FG.guard_doc(d)


class StatePageSpec(unittest.TestCase):
    def test_state_page_one_entry_per_block(self):
        s = _doc([STATE])["tensors"]["linear_attn"]
        self.assertEqual((s["block_size"], s["tokens_per_entry"], s["tail_shape"], s["min_stride0"]),
                         (33032, 33032, [1, 1, 536576], 536576))
        for stride0 in (540672, 536576):        # the served padded page, an unpadded one
            self.assertEqual(G.check_tensor("linear_attn", FakeT("torch.int8", (5, 1, 1, 536576),
                                                                 (stride0, 536576, 536576, 1), 1), s), [])

    def test_still_refused(self):
        s = _doc([STATE])["tensors"]["linear_attn"]
        for bad, needle in ((FakeT("torch.uint8", (5, 1, 1, 536576), (540672, 536576, 536576, 1), 1), "dtype"),
                            (FakeT("torch.int8", (5, 1, 1, 552960), (552960, 552960, 552960, 1), 1), "shape"),
                            (FakeT("torch.int8", (5, 1, 536576), (540672, 536576, 1), 1), "rank 3"),
                            (FakeT("torch.int8", (5, 1, 1, 536576), (4096, 536576, 536576, 1), 1), "page stride")):
            self.assertTrue(any(needle in p for p in G.check_tensor("linear_attn", bad, s)), needle)

    def test_paged_caches_unchanged(self):
        t = _doc(DSV4_CACHES)["tensors"]
        self.assertEqual({c["path"]: t[c["path"]]["tokens_per_entry"] for c in DSV4_CACHES},
                         {c["path"]: c["tokens_per_entry"] for c in DSV4_CACHES})
        paged = dict(STATE, page_shape=[33032, 16], page_dtype="float32")     # a legacy per-token page
        self.assertEqual(_doc([paged])["tensors"]["linear_attn"]["tokens_per_entry"], 1)


if __name__ == "__main__":
    unittest.main()
