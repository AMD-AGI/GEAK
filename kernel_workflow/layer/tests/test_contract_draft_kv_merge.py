"""contract_draft's KV summary (ut-lite-sgl F5): one ``_kv_entries`` pass projected to ``kv_caches`` (byte-identical
to the old ``_kv_cache_summary``: it is written verbatim into ref_stages.py's KV_CACHES) and ``kv_geometry`` (dtype
now falls back to the spec's), and the several-cache rule of ``_deploy_facts``: a layer-wide KV fact is filled only
when every cache records the same value."""

import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

if torch is not None:
    import contract_draft as CD
    import layer_capture as LC


def _old_kv_cache_summary(extra):
    """The pre-F5 ``_kv_cache_summary``, verbatim (the byte guard)."""
    out = []
    for e in LC.kv_entries(extra):
        if not isinstance(e, dict):
            continue
        spec = e.get("spec") if isinstance(e.get("spec"), dict) else {}
        shape = e.get("kv_cache_shape")
        out.append({
            "key": e.get("key"), "path": e.get("path"),
            "block_size": int(e["block_size"]) if e.get("block_size") else None,
            "tokens_per_entry": int(e["tokens_per_entry"]) if e.get("tokens_per_entry") else None,
            "window": e.get("window"),
            "dtype": str(e.get("kv_cache_dtype") or spec.get("dtype") or "").replace("torch.", "") or None,
            "record_fmt": spec.get("cache_dtype_str"),
            "page_shape": [int(x) for x in shape[1:]] if isinstance(shape, (list, tuple)) and len(shape) > 1 else None,
        })
    return out


def _old_kv_geometry(extra):
    """The pre-F5 ``_kv_geometry``, verbatim."""
    out = []
    for e in LC.kv_entries(extra):
        if not isinstance(e, dict):
            continue
        bt = e.get("block_table")
        shape = e.get("kv_cache_shape")
        out.append({"key": e.get("key"), "path": e.get("path"),
                    "kv_cache_shape": [int(x) for x in shape] if isinstance(shape, (list, tuple)) else None,
                    "kv_block_dim": int(e.get("kv_block_dim", 0) or 0),
                    "block_size": int(e["block_size"]) if e.get("block_size") else None,
                    "block_table_stride": int(bt.stride(0)) if hasattr(bt, "stride") and bt.dim() == 2 else None,
                    "dtype": str(e.get("kv_cache_dtype") or "").replace("torch.", "") or None})
    return out


def _cache(key, bs, width, *, dtype="torch.uint8", spec_dtype=None, shape=None, window=None, tpe=1, fmt=None):
    bt = torch.zeros(4, width + 3, dtype=torch.int32)[:1, :width] if width else None
    spec = {"cls": "Spec", "block_size": bs}
    if spec_dtype:
        spec["dtype"] = spec_dtype
    if fmt:
        spec["cache_dtype_str"] = fmt
    e = {"key": key, "path": key.rsplit(".", 1)[0], "spec": spec, "block_size": bs, "tokens_per_entry": tpe,
         "window": window, "kv_cache_shape": shape or [100, bs, 576], "kv_block_dim": 0, "block_table": bt}
    if dtype:
        e["kv_cache_dtype"] = dtype
    return e


def _legacy():
    return {"kv_window": [{"seq_len": 3}], "layer_name": "model.layers.1.self_attn.attn", "attn_module": "self_attn.attn",
            "block_size": 16, "kv_block_dim": 0, "kv_cache_shape": [1000, 2, 16, 128], "kv_cache_dtype": "torch.bfloat16",
            "window": None, "block_table": torch.zeros(2, 1944, dtype=torch.int32)[:, :1944]}


@unittest.skipIf(torch is None, "needs torch")
class ProjectionTest(unittest.TestCase):
    def _extras(self):
        return [
            _legacy(),
            {"kv_caches": [_cache("model.layers.3.self_attn.attn", 16, 8, fmt="fp8_ds_mla"),
                           _cache("model.layers.3.self_attn.indexer.k_cache", 16, 8, shape=[100, 16, 132])]},
            {"kv_caches": [_cache("a.attn", 256, 4, window=None, tpe=4), _cache("a.swa", 64, 0, window=128),
                           {"key": "a.state", "path": "a", "status": "no_cache", "cls": "C",
                            "spec": {"dtype": "torch.float32", "block_size": 4}}]},
            {},
            None,
        ]

    def test_kv_caches_byte_identical(self):
        for ex in self._extras():
            new, old = CD._kv_cache_summary(ex), _old_kv_cache_summary(ex)
            self.assertEqual(repr(new), repr(old))         # values, types and key order (ref_stages.py KV_CACHES)
            self.assertEqual([list(d) for d in new], [list(CD.KV_CACHE_KEYS)] * len(new))

    def test_kv_geometry_only_dtype_falls_back(self):
        for ex in self._extras():
            new, old = CD._kv_geometry(ex), _old_kv_geometry(ex)
            self.assertEqual([list(d) for d in new], [list(d) for d in old])
            for a, b in zip(new, old):
                self.assertEqual({k: v for k, v in a.items() if k != "dtype"}, {k: v for k, v in b.items() if k != "dtype"})
                if b["dtype"] is not None:
                    self.assertEqual(a["dtype"], b["dtype"])
        # the no_cache entry: None before, the spec's dtype now (as kv_caches always had)
        geo = CD._kv_geometry(self._extras()[2])
        self.assertIsNone(_old_kv_geometry(self._extras()[2])[2]["dtype"])
        self.assertEqual(geo[2]["dtype"], "float32")
        self.assertEqual(CD._kv_cache_summary(self._extras()[2])[2]["dtype"], "float32")

    def test_capture_summary_read_both_from_one_pass(self):
        ref = {"framework": {}, "steps": [{"extra": self._extras()[1], "args": [], "kwargs": {}, "boundaries": {}}]}
        cs = CD._capture_summary_read(ref)
        self.assertEqual(cs["kv_caches"], _old_kv_cache_summary(self._extras()[1]))
        self.assertEqual(cs["kv_geometry"], _old_kv_geometry(self._extras()[1]))
        self.assertNotIn("kv_cache_shape", cs)          # flat legacy keys: a single cache only (unchanged)
        cs = CD._capture_summary_read({"steps": [{"extra": _legacy()}]})
        self.assertEqual((cs["kv_cache_shape"], cs["block_size"], cs["block_table_stride"]), ([1000, 2, 16, 128], 16, 1944))

    def test_not_importable(self):
        with mock.patch.dict(sys.modules, {"layer_capture": None}):
            self.assertIsNone(CD._kv_cache_summary(_legacy()))
            self.assertIsNone(CD._kv_geometry(_legacy()))


@unittest.skipIf(torch is None, "needs torch")
class DeployFactsTest(unittest.TestCase):
    def _facts(self, extra, log_text=""):
        cap = CD._capture_summary_read({"steps": [{"extra": extra}]})
        with mock.patch.object(CD, "_capture_summary", lambda task, pt=None: cap), \
                mock.patch.object(CD, "_device_cu_count", lambda task, meta: None):
            return CD._deploy_facts("/nonexistent", {"widths": [1]}, {}, {}, "", log_text, None, None)

    def test_uniform_block_size_and_table_stride_filled(self):
        f = self._facts({"kv_caches": [_cache("l.attn", 16, 8), _cache("l.indexer.k_cache", 16, 8, shape=[9, 16, 132])]})
        self.assertEqual((f["kv_block_size"], f["block_table_stride"]), (16, 8 + 3))   # a sliced row keeps the parent stride
        self.assertIsNone(f["kv_cache_shape"])           # per cache by nature
        self.assertIsNone(f["kv_cache_stride"])

    def test_different_values_stay_none(self):
        f = self._facts({"kv_caches": [_cache("l.attn", 256, 8), _cache("l.swa", 64, 8)]})
        self.assertIsNone(f["kv_block_size"])
        self.assertEqual(f["block_table_stride"], 11)    # the table stride agrees, the block size does not
        f = self._facts({"kv_caches": [_cache("l.attn", 16, 8), _cache("l.idx", 16, 5)]})
        self.assertEqual(f["kv_block_size"], 16)
        f2 = {"kv_caches": [_cache("l.attn", 16, 8), _cache("l.idx", 16, 0)]}        # one cache without a table
        self.assertIsNone(self._facts(f2)["block_table_stride"])
        # a cache that was not allocated (no block size): not uniform -> None (conservative)
        nc = {"kv_caches": [_cache("l.attn", 16, 8), {"key": "l.s", "path": "l", "status": "no_cache", "spec": {}}]}
        self.assertIsNone(self._facts(nc)["kv_block_size"])
        self.assertIsNone(self._facts(nc)["block_table_stride"])

    def test_logged_group_size_still_the_fallback(self):
        f = self._facts({"kv_caches": [_cache("l.attn", 256, 8), _cache("l.swa", 64, 8)]},
                        log_text="kv cache group sizes (64)")
        self.assertEqual(f["kv_block_size"], 64)

    def test_single_cache_unchanged(self):
        f = self._facts(_legacy(), log_text="kv cache group sizes (16, 32)")
        self.assertEqual((f["kv_block_size"], f["block_table_stride"], f["kv_cache_shape"]),
                         (16, 1944, [1000, 2, 16, 128]))
        self.assertEqual(f["kv_cache_stride"], [4096, 2048, 128, 1])
        one = {"kv_caches": [_cache("l.attn", 16, 8)]}                    # one cache in the several-cache format
        f = self._facts(one)
        self.assertIsNone(f["kv_block_size"])            # as before: the flat fields come from the legacy record only
        self.assertIsNone(f["block_table_stride"])


if __name__ == "__main__":
    unittest.main()
