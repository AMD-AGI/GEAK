import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mk_runtime import abi  # noqa: E402


class AbiTest(unittest.TestCase):
    def test_contended_slots_sit_on_distinct_lines(self):
        offsets = [abi.OFF_ERROR, abi.OFF_LAUNCHES, abi.OFF_GRID, abi.OFF_GRID_DONE, abi.OFF_XRANK_DONE]
        offsets += [abi.rank_slot(r) for r in range(abi.MAX_RANKS)]
        offsets += [abi.xcd_release(x) for x in range(abi.MAX_XCDS)]
        lines = [o // abi.LINE for o in offsets]
        self.assertEqual(len(set(lines)), len(lines))
        self.assertTrue(all(o % abi.LINE == 0 for o in offsets))

    def test_mailboxes_follow_control_lines_and_are_aligned(self):
        self.assertGreaterEqual(abi.mailbox(0), abi.OFF_XRANK_DONE + abi.LINE)
        self.assertEqual(abi.mailbox(3) - abi.mailbox(2), 8)
        self.assertEqual(abi.region_bytes(10) % abi.LINE, 0)
        self.assertGreaterEqual(abi.region_bytes(10), abi.mailbox(9) + 8)

    def test_pack_round_trips_and_wraps_seq(self):
        self.assertEqual(abi.unpack(abi.pack(7, 0xDEADBEEF)), (7, 0xDEADBEEF))
        self.assertEqual(abi.unpack(abi.pack(1 << 32 | 5, 1)), (5, 1))
        self.assertEqual(abi.unpack(-1), (abi.PAYLOAD_MASK, abi.PAYLOAD_MASK))

    def test_error_word_decodes(self):
        self.assertIsNone(abi.decode_error(0))
        info = abi.decode_error(abi.error_word(abi.ERR_TIMEOUT, 3, 42))
        self.assertEqual((info.cause, info.rank, info.site), ("timeout", 3, 42))
        self.assertIn("rank 3", str(info))

    def test_sequence_targets_are_strictly_increasing_across_launches(self):
        targets = [abi.grid_target(s, p, 3, 80) for s in (1, 2, 3) for p in range(3)]
        self.assertEqual(targets, sorted(set(targets)))
        self.assertEqual(targets[0], 80)
        xs = [abi.xrank_seq(s, i, 2) for s in (1, 2) for i in range(2)]
        self.assertEqual(xs, [1, 2, 3, 4])

    def test_bounds(self):
        with self.assertRaises(ValueError):
            abi.rank_slot(abi.MAX_RANKS)
        with self.assertRaises(ValueError):
            abi.mailbox(-1)


if __name__ == "__main__":
    unittest.main()
