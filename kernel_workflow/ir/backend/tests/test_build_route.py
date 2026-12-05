"""No-GPU tests for build_candidate route selection + meta contract (no recompile run).

We don't invoke llc/Triton here (GPU/toolchain-gated); we assert the language dispatch
and error paths that don't need the toolchain: a missing kernel.ir and an unknown lang
must raise a clean RuntimeError, and the harness must select the right lowerer by lang.
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import geak_ir_harness as H


def _work(lang, with_ir=True):
    d = tempfile.mkdtemp(prefix="ir_route_")
    meta = {"lang": lang, "ir_tier": "llvm" if lang == "hip" else "ttgir",
            "kernel": "k", "arch": "gfx942"}
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(meta, f)
    if with_ir:
        with open(os.path.join(d, "kernel.ir"), "w") as f:
            f.write("; ir\n")
    return d, meta


class TestBuildRoute(unittest.TestCase):
    def test_missing_ir_raises(self):
        d, meta = _work("hip", with_ir=False)
        with self.assertRaises(RuntimeError):
            H.build_candidate(d, "gfx942", meta)

    def test_unknown_lang_raises(self):
        d, meta = _work("hip")
        meta["lang"] = "wasm"
        with self.assertRaises(RuntimeError):
            H.build_candidate(d, "gfx942", meta)

    def test_hip_dispatches_to_hip_lower(self):
        d, meta = _work("hip")
        with mock.patch("ir2co.hip_lower.lower",
                        return_value=(os.path.join(d, "candidate.co"),
                                      os.path.join(d, "candidate.s"))) as ml:
            cand, route = H.build_candidate(d, "gfx942", meta)
        self.assertEqual(route, "hip")
        ml.assert_called_once()

    def test_triton_dispatches_to_triton_lower(self):
        d, meta = _work("triton")
        with mock.patch("ir2co.triton_lower.lower",
                        return_value=(os.path.join(d, "candidate.co"),
                                      os.path.join(d, "candidate.s"), None)) as ml:
            cand, route = H.build_candidate(d, "gfx942", meta)
        self.assertEqual(route, "triton")
        ml.assert_called_once()

    def test_triton_lds_beyond_the_captured_dispatch_fails(self):
        d, meta = _work("triton")
        cap = os.path.join(d, "capture")
        os.mkdir(cap)
        with open(os.path.join(cap, "dispatch.json"), "w") as f:
            json.dump({"group_segment_size": 49152}, f)
        meta["capture"] = cap
        for shared, ok in ((49152, True), (65536, False)):
            ck = mock.Mock(metadata=mock.Mock(shared=shared))
            with mock.patch("ir2co.triton_lower.lower", return_value=("c", "s", ck)):
                if ok:
                    H.build_candidate(d, "gfx942", meta)
                else:
                    with self.assertRaisesRegex(RuntimeError, "LDS"):
                        H.build_candidate(d, "gfx942", meta)


if __name__ == "__main__":
    unittest.main()
