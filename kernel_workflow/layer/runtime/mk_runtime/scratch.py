"""Stage scratch: a stage's own global buffer and its cross-task completion flags (docs/skeleton.md §3.1a).

A template whose tasks hand each other partial results (split-K attention: one task per segment, an owner
task that merges them) declares **stage scratch** in its ``params.derive`` estimate::

    "scratch": [{"name": "split", "dtype": "u32", "elems": 33792}],   # this width's element count
    "scratch_bytes": 135168                                           # their total

The skeleton allocates each declared buffer once per width as a static global (``torch.zeros``, outside
graph capture; zeroed again only when the layer's control region is reset) and passes its address to the
stage parameter of the same name, as the kernel argument ``scratch:<sid>.<name>``. A standalone launcher
(the template's ``mk_stage.py``, so ``stage_gate`` / ``template_gate``) allocates the same buffers, plus a
control block (``CTL_BYTES``, zeroed once) that gives it a launch epoch.

Protocol (no grid barrier; nothing is cleared between launches, so CUDA-graph replay is fine):

- every launch has an epoch ``ctx.seq`` (the layer kernel's ``launch_begin``; standalone:
  ``StandaloneCtx``), different from every earlier launch of the same buffers;
- a producer task writes its data with ``store`` (agent-coherent, ``sc1``) and then ``post``-s its flag
  word (8 bytes in the scratch) with ``seq``: ``drain`` + CTA barrier + thread 0 stores ``seq``;
- the consumer (the owner) ``wait``-s until the flag word equals ``seq`` (every thread polls, bounded by
  ``ctx.deadline``) and only then reads the data with ``load``;
- a flag left over from an earlier launch holds an older ``seq`` and is not accepted, so the buffers never
  need clearing. Only a reset of the epoch (``PeerGroup.reset``, which restarts ``seq`` at 1) requires the
  scratch to be zeroed with it (``skeleton_fused.FusedLayer.reset`` does).

Deadlock freedom: a block runs its tasks in increasing task index (``bid`` = task, grid-stride), and the
tasks of every block run concurrently (the layer kernel is persistent; a standalone launch has at most one
block per task). A task may therefore only wait for tasks with a **lower** index: make the owner the
highest-index task of the set it merges. Then the stage is correct for any ``n_blocks >= 1``.

Timeouts: in the layer kernel a missed deadline records ``ERR_TIMEOUT`` at site ``SITE_SCRATCH`` in the error
word (every rank stops); standalone, where nobody reads an error word, it traps.

The pure-Python part (``DTYPE_BYTES``, ``nbytes``, ``check_decl``) imports neither FlyDSL nor torch.
"""

from __future__ import annotations

import re

from . import abi

SITE_SCRATCH = 300                   # error-word site of a scratch flag timeout
CTL_BYTES = abi.region_bytes(0)      # standalone control block: a region without mailboxes
FLAG_BYTES = 8                       # one flag word (the epoch, u64)
DTYPE_BYTES = {"u8": 1, "i8": 1, "u16": 2, "i16": 2, "bf16": 2, "f16": 2, "u32": 4, "i32": 4, "f32": 4,
               "u64": 8, "i64": 8}
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def nbytes(decl) -> int:
    """Bytes of one declared scratch buffer ``{"name", "dtype", "elems"}`` (``elems`` an int)."""
    return int(decl["elems"]) * DTYPE_BYTES[str(decl["dtype"])]


def check_decl(decls) -> list:
    """Why ``decls`` (a template estimate's ``scratch`` list) is not a valid declaration ([] if it is)."""
    out, seen = [], set()
    if not isinstance(decls, list):
        return [f"scratch must be a list of {{name, dtype, elems}}, got {type(decls).__name__}"]
    for i, x in enumerate(decls):
        if not isinstance(x, dict):
            out.append(f"scratch[{i}] is not an object")
            continue
        name = x.get("name")
        if not isinstance(name, str) or not _NAME.match(name):
            out.append(f"scratch[{i}]: name {name!r} is not an identifier")
        elif name in seen:
            out.append(f"scratch[{i}]: name {name!r} declared twice")
        seen.add(name)
        if x.get("dtype") not in DTYPE_BYTES:
            out.append(f"scratch[{i}]: dtype {x.get('dtype')!r} not one of {sorted(DTYPE_BYTES)}")
        e = x.get("elems")
        if not isinstance(e, int) or isinstance(e, bool) or e < 1:
            out.append(f"scratch[{i}]: elems {e!r} is not a positive int")
    return out


# --------------------------------------------------------------------------- device side

def _d():
    from . import device as d
    return d


class StandaloneCtx:
    """The ``ctx`` a standalone launcher hands a stage that uses scratch flags: the attributes of
    ``skeleton_layer.Ctx`` the protocol reads (``seq``, ``deadline``, ``region``, ``peers``, ``rank``),
    with the epoch kept in the control block ``ctl`` (``CTL_BYTES``, zeroed once, then never touched by
    the host). Construct it at the top of the kernel body (every block, every thread) and call ``end()``
    as the body's last statement."""

    standalone = True

    def __init__(self, ctl, *, n_blocks: int, tid, timeout_us: float = 2_000_000):
        d = _d()
        self.region = d.as_i64(ctl)
        self.peers, self.rank, self.tid, self.n_blocks = [], 0, tid, int(n_blocks)
        self.seq = d.launch_begin(self.region)
        self.deadline = d.deadline_after(d.c_i64(d.ticks_for_us(timeout_us)))

    def end(self):
        """Retire this block; the last one publishes the epoch for the next launch."""
        _d().launch_end(self.region, self.seq, self.n_blocks, self.tid)


def store(base, offset, bits):
    """Store scratch data (an integer of 1 to 8 bytes, or a vector of 4 i32 with ``base`` wave-uniform)
    at ``base + offset`` bytes, agent-coherent (what ``load`` on another CU reads after ``wait``)."""
    d = _d()
    d.store_handoff(base, offset, bits, d.AGENT)


def load(base, offset, nbytes_: int):
    """``nbytes_`` (1, 2, 4, 8 or 16) of scratch data another task ``store``-d before its ``post``."""
    d = _d()
    return d.load_handoff(base, offset, nbytes_, d.AGENT)


def post(ctx, base, offset, *, tid, enabled=None):
    """Every thread of the CTA: this task's scratch stores are done; thread 0 sets the flag word at
    ``base + offset`` (8-byte aligned) to ``ctx.seq`` (unless ``enabled`` is false)."""
    from flydsl._mlir.dialects import arith
    from flydsl.expr import gpu

    d = _d()
    d.drain()
    gpu.barrier()
    lead = d._cmp(arith.CmpIPredicate.eq, d.as_i32(tid), d.c_i32(0))
    if enabled is not None:
        lead = arith.AndIOp(lead, d._raw(enabled)).result
    with d.when(lead):
        d.store_coherent(d.addr(base, offset), d.as_i64(ctx.seq), d.AGENT)


def wait(ctx, base, offset):
    """Every thread of the CTA: wait until the flag word at ``base + offset`` holds ``ctx.seq``; then the
    poster's ``store``-d data is visible to ``load``. Returns ``ok`` (i1). A missed deadline records a
    timeout (layer kernel) or traps (standalone)."""
    from flydsl._mlir.dialects import arith

    d = _d()
    want = d.as_i64(ctx.seq)
    _, ok = d.wait_until(d.addr(base, offset), lambda w: d._cmp(arith.CmpIPredicate.eq, w, want),
                         deadline=ctx.deadline, region=ctx.region, scope=d.AGENT, direct=True)
    if getattr(ctx, "standalone", False):
        with d.when(d.not_(ok)):
            d.abort_launch()
    else:
        d.report_unless(ok, region=ctx.region, peer_regions=ctx.peers, rank=ctx.rank, site=SITE_SCRATCH)
    return ok
