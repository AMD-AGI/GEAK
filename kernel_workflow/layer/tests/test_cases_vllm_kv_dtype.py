"""CPU tests: the compact KV cache keeps the captured pages' dtype (bf16 KV, --kv-cache-dtype auto)."""

import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "scripts"))

import cases_vllm as CV  # noqa: E402

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


class _Env:
    """The parts of LayerEnv that decode_kv / fresh_kv use, on the CPU."""
    device = "cpu"

    def metadata(self, seq_lens, bt, slots):
        return None


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class KvCacheDtypeTest(unittest.TestCase):
    def _pages(self, dtype):
        g = torch.Generator().manual_seed(0)
        x = torch.randn(3, 2, 16, 8, generator=g)
        if dtype == torch.uint8:   # an fp8 cache as vLLM holds it: raw codes
            return (x * 40).to(torch.int16).clamp(0, 255).to(torch.uint8)
        return x.to(dtype)

    def test_decode_kv_keeps_bf16_pages(self):
        p = self._pages(torch.bfloat16)
        kw = {"seq_len": 40, "first_block": 0, "block_ids": torch.tensor([5, 6, 7]), "pages": p}
        kv = CV.LayerEnv.decode_kv(_Env(), [kw], [7], 16, list(p.shape[1:]))
        self.assertEqual(kv.cache.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(kv.cache[0:3], p))

    def test_decode_kv_fp8_codes_unchanged(self):
        p = self._pages(torch.uint8)
        kw = {"seq_len": 40, "first_block": 0, "block_ids": torch.tensor([5, 6, 7]), "pages": p}
        kv = CV.LayerEnv.decode_kv(_Env(), [kw], [7], 16, list(p.shape[1:]))
        self.assertEqual(kv.cache.dtype, torch.uint8)
        self.assertTrue(torch.equal(kv.cache[0:3], p))

    def test_fresh_kv_keeps_seed_dtype(self):
        p = self._pages(torch.bfloat16)
        kv = CV.LayerEnv.fresh_kv(_Env(), [3], 16, list(p.shape[1:]), 2, seed=[p[:2]])
        self.assertEqual(kv.cache.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(kv.cache[0:2], p[:2]))

    def test_reused_cache_of_other_dtype_is_refused(self):
        p = self._pages(torch.bfloat16)
        kw = {"seq_len": 40, "first_block": 0, "block_ids": torch.tensor([5, 6, 7]), "pages": p}
        cache = torch.zeros(4, *p.shape[1:], dtype=torch.uint8)
        with self.assertRaises(ValueError):
            CV.LayerEnv.decode_kv(_Env(), [kw], [7], 16, list(p.shape[1:]), cache=cache)


class _PlannedEnv(_Env):
    """input_source prefix: ``planned_kv`` set, ``planned_cache`` records its calls (a strided view in the real env)."""
    planned_kv = True

    def __init__(self):
        self.calls = []

    def planned_cache(self, n_blocks, page_shape, dtype):
        self.calls.append((int(n_blocks), list(page_shape), dtype))
        return torch.zeros([int(n_blocks)] + list(page_shape), dtype=dtype)


@unittest.skipUnless(HAVE_TORCH, "needs torch")
class PlannedCacheGateTest(unittest.TestCase):
    """The engine-layout cache (T2: ROCM_ATTN picks its kernel by the cache strides) only on the live-prefix path;
    an env without ``planned_kv`` (an MK_KV_LAYOUT=contract leg) keeps the plain tensor and never calls planned_cache."""

    def _kw(self):
        p = torch.randn(3, 2, 16, 8, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
        return p, {"seq_len": 40, "first_block": 0, "block_ids": torch.tensor([5, 6, 7]), "pages": p}

    def test_dump_env_never_plans(self):
        env = _Env()
        self.assertFalse(getattr(env, "planned_kv", False))
        p, kw = self._kw()
        kv = CV.LayerEnv.decode_kv(env, [kw], [7], 16, list(p.shape[1:]))       # would raise if planned_cache ran
        self.assertTrue(kv.cache.is_contiguous())
        kv = CV.LayerEnv.fresh_kv(env, [3], 16, list(p.shape[1:]), 2, seed=[p[:2]])
        self.assertTrue(kv.cache.is_contiguous())

    def test_prefix_env_plans_decode_and_fresh(self):
        env = _PlannedEnv()
        p, kw = self._kw()
        kv = CV.LayerEnv.decode_kv(env, [kw], [7], 16, list(p.shape[1:]))
        self.assertTrue(torch.equal(kv.cache[0:3], p))
        CV.LayerEnv.fresh_kv(env, [3], 16, list(p.shape[1:]), 2, seed=[p[:2]])
        self.assertEqual([c[0] for c in env.calls], [4, 3])
        self.assertTrue(all(c[2] == torch.bfloat16 for c in env.calls))

    def test_reused_cache_is_not_replanned(self):
        env = _PlannedEnv()
        p, kw = self._kw()
        cache = torch.zeros(4, *p.shape[1:], dtype=torch.bfloat16)
        CV.LayerEnv.decode_kv(env, [kw], [7], 16, list(p.shape[1:]), cache=cache, pages=False)
        self.assertEqual(env.calls, [])


if __name__ == "__main__":
    unittest.main()
