"""fw_sglang.alloc_tokens on a paged allocator (w300_eval GLM-5.3: SGLang DSA pool page_size 64 floors the request)."""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))

import fw_sglang as FS  # noqa: E402


class _Paged:
    """SGLang PagedTokenToKVPoolAllocator.alloc semantics: floor to whole pages, contiguous indices of the pages."""

    def __init__(self, page_size, pages):
        import torch
        self.page_size, self.free_pages, self.torch = page_size, torch.arange(1, pages + 1), torch

    def alloc(self, need):
        n = need // self.page_size
        if n > len(self.free_pages):
            return None
        out, self.free_pages = self.free_pages[:n], self.free_pages[n:]
        return (out[:, None] * self.page_size + self.torch.arange(self.page_size)).reshape(-1)


class AllocTokensPagedTest(unittest.TestCase):
    def setUp(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("needs torch")

    def test_unaligned_request_gets_n_rows_on_whole_pages(self):
        a = _Paged(64, 100)
        ids = FS.alloc_tokens(a, 1032, "cpu")
        self.assertEqual(ids.numel(), 1032)
        self.assertEqual(len(a.free_pages), 100 - 17)
        self.assertEqual(int(ids[0]) % 64, 0)
        self.assertEqual(len(set((ids // 64).tolist())), 17)

    def test_aligned_and_page_size_one(self):
        self.assertEqual(FS.alloc_tokens(_Paged(64, 4), 128, "cpu").numel(), 128)
        self.assertEqual(FS.alloc_tokens(_Paged(1, 50), 7, "cpu").numel(), 7)

    def test_exhausted_pool_names_the_padded_size(self):
        with self.assertRaisesRegex(RuntimeError, "no 128 free tokens"):
            FS.alloc_tokens(_Paged(64, 1), 65, "cpu")


if __name__ == "__main__":
    unittest.main()
