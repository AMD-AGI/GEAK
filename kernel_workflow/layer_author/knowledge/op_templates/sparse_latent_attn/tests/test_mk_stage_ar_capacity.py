"""CPU test (stdlib + unittest, fakes for torch / the stage / mk_runtime): ``mk_stage``'s all-reduce partials
buffer is sized once for the widest launch the filled copy serves, so width 1 then width 4 (one shared copy) never
exceed it, every all-reduce shares the same slot capacity, and a width above the capacity is refused before any
launch.

    python3 -m unittest tests/test_mk_stage_ar_capacity.py
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TDIR = os.path.dirname(HERE)
HIDDEN = 1024


def _load_params():
    spec = importlib.util.spec_from_file_location("_slat_params_cap", os.path.join(TDIR, "params.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Ptr:
    def __init__(self, nbytes=0):
        self.nbytes = nbytes

    def data_ptr(self):
        return 0x1000


class FakePeerGroup:
    made = []

    def __init__(self, rank, world_size, device, buffers, group):
        self.rank, self.world_size, self.region = rank, world_size, 0
        self.region_ptrs_dev = _Ptr()
        self.buffer_bytes = dict(buffers)
        self.buffers = {k: _Ptr(v) for k, v in buffers.items()}
        self.buffer_ptrs_dev = {k: _Ptr() for k in buffers}
        FakePeerGroup.made.append(self)


def _fake_build_allreduce(**kw):
    calls = _fake_build_allreduce.calls
    calls.append(kw)
    return lambda *a, **k: None


_fake_build_allreduce.calls = []


def _load_mk_stage():
    torch = types.ModuleType("torch")
    for n in ("float8_e4m3fnuz", "bfloat16", "float32", "uint8", "int32", "int64"):
        setattr(torch, n, n)
    stage = types.ModuleType("stage_sparse_latent_attn")
    for n in ("ARG_NAMES", "BT_ARGS"):
        setattr(stage, n, ())
    for n in ("CMAIN", "CIDX", "IK_EPB", "HEAD_DIM", "INDEX_DIM", "INDEX_HEADS", "N_HEADS", "O_GROUPS", "O_LORA",
              "Q_LORA", "QKV_ROWS"):
        setattr(stage, n, 1)
    stage.AR, stage.AR_ROUND, stage.HAS_CMP, stage.HAS_IDX = True, "rne", False, False
    stage.HIDDEN, stage.MAX_BLOCKS = HIDDEN, 1024
    stage.OUT_PORT, stage.POS_PORT, stage.X_PORT = "o", "pos", "h"
    for n in ("flags_bytes", "sparse_latent_attn_launcher", "stage_sparse_latent_attn", "ws_bytes"):
        setattr(stage, n, lambda *a, **k: None)
    rt = types.ModuleType("mk_runtime")
    rt.__path__ = []
    scratch = types.ModuleType("mk_runtime.scratch")
    scratch.CTL_BYTES = 64
    host = types.ModuleType("mk_runtime.host")
    host.PeerGroup = FakePeerGroup
    sk = types.ModuleType("mk_runtime.selftest_kernels")
    sk.build_allreduce = _fake_build_allreduce
    rt.scratch, rt.host, rt.selftest_kernels = scratch, host, sk
    fakes = {"torch": torch, "stage_sparse_latent_attn": stage, "mk_runtime": rt, "mk_runtime.scratch": scratch,
             "mk_runtime.host": host, "mk_runtime.selftest_kernels": sk}
    with mock.patch.dict(sys.modules, fakes):
        spec = importlib.util.spec_from_file_location("_slat_mk_stage_cap", os.path.join(TDIR, "mk_stage.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


class ArCapacity(unittest.TestCase):
    def setUp(self):
        FakePeerGroup.made.clear()
        _fake_build_allreduce.calls.clear()
        self.ms = _load_mk_stage()
        self.env = mock.patch.dict(os.environ, {"RANK": "0", "WORLD_SIZE": "1"})
        self.env.start()
        # _peer_group imports torch.distributed lazily: the fake torch with a fake distributed (world 1: unused)
        dist = types.ModuleType("torch.distributed")
        self.ms.torch.distributed = dist
        self.mods = mock.patch.dict(sys.modules, {"torch": self.ms.torch, "torch.distributed": dist})
        self.mods.start()

    def tearDown(self):
        self.mods.stop()
        self.env.stop()

    def test_max_width_matches_params(self):
        self.assertEqual(self.ms._AR_MAX_WIDTH, _load_params().MAX_WIDTH)
        self.assertEqual(self.ms._AR_SLOT_ELEMS, self.ms._AR_MAX_WIDTH * HIDDEN)

    def test_width1_then_width4_fit_one_buffer(self):
        for width in (1, 4):
            n = width * HIDDEN
            pg = self.ms._peer_group("cuda:0", n)
            self.ms._allreduce(n)
        self.assertEqual(len(FakePeerGroup.made), 1)
        cap_bytes = FakePeerGroup.made[0].buffer_bytes["partials"]
        self.assertEqual(cap_bytes, 2 * self.ms._AR_SLOT_ELEMS * 2)       # two bf16 halves of the max slot
        self.assertEqual([c["n_elems"] for c in _fake_build_allreduce.calls], [HIDDEN, 4 * HIDDEN])
        for c in _fake_build_allreduce.calls:                              # same slot stride for every size
            self.assertEqual(c["slot_elems"], self.ms._AR_SLOT_ELEMS)
            self.assertLessEqual(2 * c["slot_elems"] * 2, cap_bytes)
            self.assertLessEqual(c["n_elems"], c["slot_elems"])
        self.assertIs(pg, FakePeerGroup.made[0])

    def test_oversize_refused(self):
        n = (self.ms._AR_MAX_WIDTH + 1) * HIDDEN
        with self.assertRaises(RuntimeError):
            self.ms._peer_group("cuda:0", n)
        self.assertEqual(FakePeerGroup.made, [])
        self.ms._peer_group("cuda:0", HIDDEN)
        with self.assertRaises(RuntimeError):
            self.ms._allreduce(n)
        self.assertEqual(_fake_build_allreduce.calls, [])

    def test_run_refuses_oversize_width_before_launch(self):
        w = self.ms._AR_MAX_WIDTH + 1
        x = types.SimpleNamespace(shape=(w, HIDDEN), dtype="bfloat16", is_contiguous=lambda: True)
        pos = types.SimpleNamespace(dtype="int64")
        with mock.patch.object(self.ms, "_weights", side_effect=AssertionError("launched")):
            with self.assertRaisesRegex(RuntimeError, "refused"):
                self.ms.run(None, h=x, pos=pos, kv=object())


if __name__ == "__main__":
    unittest.main()
