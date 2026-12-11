"""GEAK: multi-kernel compiler assembly (HIP translation unit) — resource facts come from the
named kernel's .amdhsa_kernel block, not the first descriptor in the file."""
import unittest

import resource_model as R

SRC = """\t.amdhsa_kernel k1
\t\t.amdhsa_group_segment_fixed_size 512
\t\t.amdhsa_next_free_vgpr 40
\t.end_amdhsa_kernel
\t.amdhsa_kernel k2
\t\t.amdhsa_group_segment_fixed_size 65536
\t\t.amdhsa_next_free_vgpr 97
\t.end_amdhsa_kernel
"""


class KernelDescriptorScopeTest(unittest.TestCase):
    def test_block_of_the_named_kernel(self):
        block = R._kernel_descriptor_block(SRC, "k2")
        self.assertEqual(R._first_int(R._DECL["lds_bytes"], block), 65536)
        self.assertEqual(R._first_int(R._DECL["next_free_vgpr"], block), 97)
        self.assertEqual(R._kernel_descriptor_block(SRC, "k3"), "")
        self.assertNotIn("65536", R._kernel_descriptor_block(SRC, "k1"))


if __name__ == "__main__":
    unittest.main()
