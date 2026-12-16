"""The ``linear`` template's split-K finish takes the partial layout at the CALL's width (D2): a direct kernel that
calls one filled stage at several widths (decode 1, MTP verify 4 / 8 / 16) overlapped the tiles' partials and the
arrival counters when the stride came from the fill's WIDTH constant (garbage at width > WIDTH). Source check: the
function reads no module-level PSTRIDE / CNT_BASE and derives them from ``width``; ws_words(width) is the same size."""

import ast
import os
import unittest

_T = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "knowledge", "op_templates", "linear",
                  "stage_linear.py")


class LinearSplitWidthTest(unittest.TestCase):
    def test_split_finish_uses_call_width(self):
        tree = ast.parse(open(_T).read())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_split_finish")
        names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
        self.assertNotIn("PSTRIDE", names)
        self.assertNotIn("CNT_BASE", names)
        src = ast.get_source_segment(open(_T).read(), fn)
        self.assertIn("pstride = width * RPC * TILE_COLS", src)
        self.assertIn("cnt_base = TASKS * SPLIT_K * pstride", src)

    def test_ws_words_matches_the_layout(self):
        tree = ast.parse(open(_T).read())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "ws_words")
        src = ast.get_source_segment(open(_T).read(), fn)
        # partials TASKS * SPLIT_K * (width * RPC * TILE_COLS), then one counter per tile at cnt_base
        self.assertIn("TASKS * SPLIT_K * width * RPC * TILE_COLS + TASKS", src)


if __name__ == "__main__":
    unittest.main()
