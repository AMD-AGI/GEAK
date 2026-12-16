"""The interface between a stage body and the layer skeleton (docs/skeleton.md §5.1).

A stage body is a trace-time Python function ``body(io, ...)`` that, per output tile it owns,
waits for the input tiles it reads (``io.wait``), computes, and publishes (``io.publish``).

- ``StandaloneIO``: the stage runs alone (StageAuthor, calibration); inputs are ready at launch,
  waits and publishes emit no IR.
- ``SkeletonIO``: the stage runs inside the layer kernel; each hand-off port owns a contiguous
  range of mailboxes (one per tile), tagged with the launch epoch ``seq`` from ``launch_begin``.

Every thread of the CTA must call ``wait`` and ``publish``; ``tile`` must be uniform across the CTA.

Two hand-off disciplines (``SkeletonIO(direct=...)``):

- fenced (default): bodies use plain loads and stores; ``publish`` releases and ``wait`` acquires at
  ``scope`` (on gfx942: an L2 write-back per publish, an L2 invalidate per wait).
- direct: bodies store hand-off data with ``device.store_coherent`` (or ``sc1`` buffer stores) and
  read it with ``device.load_coherent`` (or ``sc1`` buffer loads); ``publish`` only drains this
  CTA's stores before the tag, ``wait`` only polls. No cache maintenance.

A stage body reads its hand-off inputs with ``io.load`` and writes its hand-off outputs with
``io.store`` in both IOs, so the code a stage gate runs is the code the skeleton runs, under
either discipline.
"""

from __future__ import annotations

from flydsl._mlir.dialects import arith

from . import device as d


class _HandoffData:
    scope = d.AGENT

    def load(self, base, offset, nbytes: int):
        """``nbytes`` (1, 2, 4, 8: an integer; 16: a vector of 4 i32, ``base`` wave-uniform) of a hand-off
        input at ``base + offset`` bytes."""
        return d.load_handoff(base, offset, nbytes, self.scope)

    def store(self, base, offset, bits):
        """Store ``bits`` (an integer of 1 to 8 bytes, or a vector of 4 i32 with ``base`` wave-uniform) of a
        hand-off output at ``base + offset`` bytes."""
        d.store_handoff(base, offset, bits, self.scope)


class StandaloneIO(_HandoffData):
    direct = False

    def wait(self, port: str, tile):
        return d._true()

    def wait_all(self, port: str, threads: int):
        pass

    def publish(self, port: str, tile, enabled=None):
        pass


class SkeletonIO(_HandoffData):
    """``ports``: {port: (first mailbox index, n_tiles)}; ``sites``: {port: error-word site} for timeouts.
    ``peer_regions``: the other ranks' regions, so a timeout here stops them too."""

    def __init__(self, *, region, seq, tid, deadline, ports: dict, sites: dict, rank=0, scope=d.AGENT,
                 peer_regions=(), direct=False):
        self.region, self.seq, self.tid, self.deadline = region, seq, tid, deadline
        self.ports, self.sites, self.rank, self.scope = ports, sites, rank, scope
        self.peer_regions = list(peer_regions)
        self.direct = bool(direct)

    def _index(self, port, tile):
        base, _ = self.ports[port]
        return arith.AddIOp(d.as_i32(base), d.as_i32(tile)).result

    def wait(self, port: str, tile):
        """i1: tile ``tile`` of ``port`` carries this launch's tag; a timeout is recorded otherwise.

        Every thread polls and acquires for itself, so no CTA barrier is needed before reading.
        """
        _, ok = d.mailbox_get(self.region, self._index(port, tile), self.seq,
                              deadline=self.deadline, scope=self.scope, direct=self.direct)
        d.report_unless(ok, region=self.region, peer_regions=self.peer_regions, rank=self.rank,
                        site=self.sites[port])
        return ok

    def wait_all(self, port: str, threads: int):
        """Wait for every tile of ``port``: thread j polls tiles j, j + threads, ... in parallel, then a CTA
        barrier and an acquire fence make all of them visible to every thread. ``threads``: the CTA size."""
        from flydsl.expr import gpu

        _, n_tiles = self.ports[port]

        def one(t):
            _, ok = d.mailbox_get(self.region, self._index(port, t), self.seq,
                                  deadline=self.deadline, scope=self.scope, direct=True)
            d.report_unless(ok, region=self.region, peer_regions=self.peer_regions, rank=self.rank,
                            site=self.sites[port])
        d.grid_stride(self.tid, n_tiles, d.c_i64(threads), one)
        gpu.barrier()
        d.fence_acquire(d.WORKGROUP if self.direct else self.scope)

    def publish(self, port: str, tile, enabled=None):
        """Release this CTA's stores of the tile, then thread 0 posts the tag (unless ``enabled`` is false)."""
        from flydsl.expr import gpu

        if self.direct:
            d.drain()
        else:
            d.fence_release(self.scope)
        gpu.barrier()
        lead = d._cmp(arith.CmpIPredicate.eq, d.as_i32(self.tid), d.c_i32(0))
        if enabled is not None:
            lead = arith.AndIOp(lead, d._raw(enabled)).result
        with d.when(lead):
            d.mailbox_put(self.region, self._index(port, tile), self.seq, d.as_i32(tile), scope=self.scope,
                          direct=self.direct)
