"""Byte layout of the monokernel control region (pure Python; no torch, no FlyDSL).

Every monokernel rank owns ONE control region, allocated uncached and exported to
its TP peers over IPC. Device code (``device.py``) and host code (``host.py``)
both derive offsets from this module, so the two can never disagree.

Each slot that more than one agent writes sits on its own 128-byte line: a poller
spinning on one slot must not be invalidated by writes to a neighbour.

Layout (byte offsets from the region base)::

    0      header       magic u32 | version u32 | n_ranks u32 | n_mailboxes u32
    128    error        u64 sticky error word (0 = healthy)
    256    launches     u64 launch counter (incremented once per launch)
    384    rank_slots   MAX_RANKS x u64, LINE stride   (cross-rank barrier arrivals)
    ...    xcd_release  MAX_XCDS  x u64, LINE stride   (per-chiplet release words)
    ...    grid         u64 monotonic arrive counter (grid barriers)
    ...    grid_done    u64 monotonic end-of-launch counter
    ...    xrank_done   u64 last finished cross-rank phase (block 0 -> other blocks)
    ...    mailboxes    n_mailboxes x u64, 8-byte stride (tagged value+seq)

Launch epoch. ``launches`` doubles as the epoch: a launch reads it at entry
(``seq = launches + 1``) and the last workgroup to finish publishes ``seq``.
Kernels on one stream do not overlap, so every workgroup of a launch reads the
same value, and graph replays get a fresh ``seq`` without host arguments.
"""

from __future__ import annotations

from dataclasses import dataclass

MAGIC = 0x4D4B5254  # "MKRT"
VERSION = 1
LINE = 128
MAX_RANKS = 8
MAX_XCDS = 8

OFF_HEADER = 0
OFF_ERROR = 1 * LINE
OFF_LAUNCHES = 2 * LINE
OFF_RANK_SLOTS = 3 * LINE
OFF_XCD_RELEASE = OFF_RANK_SLOTS + MAX_RANKS * LINE
OFF_GRID = OFF_XCD_RELEASE + MAX_XCDS * LINE
OFF_GRID_DONE = OFF_GRID + LINE
OFF_XRANK_DONE = OFF_GRID_DONE + LINE
OFF_MAILBOXES = OFF_XRANK_DONE + LINE

SEQ_BITS = 32
PAYLOAD_MASK = (1 << 32) - 1

# Error word: low byte = cause, next 8 bits = reporting rank, high 32 bits = site id.
ERR_TIMEOUT = 0x01
ERR_PEER_ABORT = 0x02
ERR_BAD_SEQ = 0x03
ERR_USER = 0x10
ERR_NAMES = {
    ERR_TIMEOUT: "timeout",
    ERR_PEER_ABORT: "peer_abort",
    ERR_BAD_SEQ: "bad_seq",
    ERR_USER: "user",
}


def rank_slot(rank: int) -> int:
    if not 0 <= rank < MAX_RANKS:
        raise ValueError(f"rank {rank} outside [0, {MAX_RANKS})")
    return OFF_RANK_SLOTS + rank * LINE


def xcd_release(xcd: int) -> int:
    if not 0 <= xcd < MAX_XCDS:
        raise ValueError(f"xcd {xcd} outside [0, {MAX_XCDS})")
    return OFF_XCD_RELEASE + xcd * LINE


def mailbox(index: int) -> int:
    if index < 0:
        raise ValueError("mailbox index must be >= 0")
    return OFF_MAILBOXES + index * 8


def region_bytes(n_mailboxes: int) -> int:
    end = OFF_MAILBOXES + max(0, int(n_mailboxes)) * 8
    return (end + LINE - 1) // LINE * LINE


def grid_target(seq: int, phase: int, barriers_per_launch: int, n_blocks: int) -> int:
    """Arrive-counter value that ends grid barrier ``phase`` of launch ``seq`` (seq >= 1)."""
    return ((seq - 1) * barriers_per_launch + phase + 1) * n_blocks


def xrank_seq(seq: int, index: int, xrank_per_launch: int) -> int:
    """Sequence number of cross-rank phase ``index`` of launch ``seq`` (seq >= 1)."""
    return (seq - 1) * xrank_per_launch + index + 1


def pack(seq: int, payload: int) -> int:
    """Tagged mailbox word: seq in the high 32 bits, payload in the low 32 bits."""
    return ((int(seq) & PAYLOAD_MASK) << SEQ_BITS) | (int(payload) & PAYLOAD_MASK)


def unpack(word: int) -> tuple[int, int]:
    word = int(word) & ((1 << 64) - 1)
    return word >> SEQ_BITS, word & PAYLOAD_MASK


def error_word(cause: int, rank: int, site: int) -> int:
    return ((int(site) & PAYLOAD_MASK) << 32) | ((int(rank) & 0xFF) << 8) | (int(cause) & 0xFF)


@dataclass(frozen=True)
class ErrorInfo:
    cause: str
    rank: int
    site: int

    def __str__(self) -> str:
        return f"{self.cause} reported by rank {self.rank} at site {self.site}"


def decode_error(word: int) -> ErrorInfo | None:
    word = int(word) & ((1 << 64) - 1)
    if word == 0:
        return None
    cause = word & 0xFF
    return ErrorInfo(ERR_NAMES.get(cause, f"0x{cause:02x}"), (word >> 8) & 0xFF, word >> 32)
