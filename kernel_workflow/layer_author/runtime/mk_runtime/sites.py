"""Deadline sites of a layer kernel and their translation (docs/direct_layer.md §5.5; pure Python).

A wait that times out records ``abi.error_word(ERR_TIMEOUT, rank, site)`` in the sticky error word of
its control region and tells the peers to stop (``device.report_unless`` / ``stage_io.SkeletonIO``).
The site is the only thing the word says about *where* the kernel hung, so the convention is:

- **one site per hand-off port**: every wait on a port's tiles reports that port's site, and no two
  ports share one; an all-reduce gets its own sites (grid barrier, cross-rank barrier);
- the kernel module exports the table ``{site: {"stage", "port", ...}}`` that says which port a site
  stands for, and (in the probe build, ``mk_runtime.probe``) hands it to the probe with the word.

``stage_probe.py`` and ``fuse_gate.py --phase direct`` read the word back after a call and turn it into
"rank R, stage S, waiting for port P" with :func:`translate`.

Two ways to get a table:

- :func:`port_sites` allocates one site per (stage, input port) for a kernel written by hand
  (route=direct): ``SITES = port_sites({"attn": ["q_rot", "k_rot", "v"], ...})`` gives
  ``{("attn", "q_rot"): 1000, ...}``; :func:`table` turns it into the translation table.
- :func:`layout_table` reads the allocation a skeleton layout already made (``skeleton_layer``:
  ``Layout.sites`` = one site per hand-off value from ``SITE_HANDOFF`` = 100, all-reduce phase j at
  ``SITE_ALLREDUCE + 2j`` (grid barrier) and ``+ 2j + 1`` (cross-rank barrier) from 200). A value read by
  several stages has one site, so the table names its producer and every consumer: the producer is
  the one to check ("does it publish under every block count?", §8), the waiting consumer is one of
  the listed ones.
"""

from __future__ import annotations

from . import abi

PORT_SITE_BASE = 1000          # port_sites(): above the skeleton's 100 / 200 ranges
SKELETON_SITE_HANDOFF = 100    # skeleton_layer.SITE_HANDOFF
SKELETON_SITE_ALLREDUCE = 200  # skeleton_layer.SITE_ALLREDUCE


def port_sites(inputs_by_stage, base: int = PORT_SITE_BASE):
    """``{(stage, input port): site}``, one site per waited-on port, in the given order (stages in layer
    order, ports in declaration order), from ``base``. Deterministic: the same ports give the same sites."""
    out, k = {}, 0
    for sid, ports in (inputs_by_stage.items() if isinstance(inputs_by_stage, dict) else inputs_by_stage):
        for p in ports:
            if (sid, p) in out:
                raise ValueError(f"port {sid}.{p} listed twice")
            out[(sid, p)] = base + k
            k += 1
    return out


def table(sites, *, producers=None):
    """The translation table ``{site: {"stage", "port", "role", "producer"}}`` of :func:`port_sites`'s
    allocation. ``producers``: optional ``{(stage, input port): "producer_stage.output"}``."""
    out = {}
    for (sid, port), site in sites.items():
        if site in out:
            raise ValueError(f"site {site} used by {out[site]['stage']}.{out[site]['port']} and {sid}.{port}")
        out[int(site)] = {"stage": sid, "port": port, "role": "wait",
                          "producer": (producers or {}).get((sid, port))}
    return out


def layout_table(layout):
    """The translation table of a ``skeleton_layer.Layout`` (duck-typed: ``sites`` {value key: site},
    ``binding`` {"stage.input": value key}, ``allreduce`` [stage ids])."""
    consumers = {}
    for cport, key in (getattr(layout, "binding", None) or {}).items():
        consumers.setdefault(key, []).append(cport)
    out = {}
    for key, site in (getattr(layout, "sites", None) or {}).items():
        cons = sorted(consumers.get(key, []))
        first = cons[0].split(".", 1) if cons else [None, None]
        out[int(site)] = {"stage": first[0] if len(cons) == 1 else None,
                          "port": first[1] if len(cons) == 1 else key.split(".", 1)[-1],
                          "role": "wait", "producer": key, "consumers": cons}
    for j, sid in enumerate(getattr(layout, "allreduce", None) or []):
        for k, what in ((0, "grid barrier before the cross-rank sum"), (1, "cross-rank barrier of the sum")):
            out[SKELETON_SITE_ALLREDUCE + 2 * j + k] = {"stage": sid, "port": None, "role": "allreduce",
                                                        "producer": sid, "consumers": [], "what": what}
    return out


def unpublished(ports, read_u64, seq):
    """``{port key: [tiles]}`` whose mailbox does not carry launch ``seq``'s tag after the launch: the tiles
    their producer never published. ``ports``: {key: (first mailbox, n_tiles)} (``SkeletonIO.ports``,
    ``skeleton_layer.Layout.ports``); ``read_u64(offset)`` reads the control region (``PeerGroup._read_u64``);
    ``seq``: the launch's epoch (``PeerGroup.launches()`` once the launch ended). The error word names the
    first waiter that gave up -- with one deadline for the whole launch, that can be a stage downstream of
    the missing publish; the unpublished tiles name the publish itself."""
    tag = int(seq) & abi.PAYLOAD_MASK
    out = {}
    for key, (first, n) in ports.items():
        miss = [t for t in range(int(n)) if (int(read_u64(abi.mailbox(int(first) + t))) >> abi.SEQ_BITS) != tag]
        if miss:
            out[key] = miss
    return out


def _norm(tab):
    return {int(k): v for k, v in (tab or {}).items()}


def translate(word, tab=None):
    """``None`` for a healthy word, else ``{"cause", "rank", "site", "stage", "port", "producer",
    "consumers", "text"}``. ``tab``: a table of :func:`table` / :func:`layout_table` (JSON round trips
    turn its keys into strings; both are accepted). A site the table does not know is reported as such."""
    if isinstance(word, abi.ErrorInfo):
        info = word
    else:
        info = abi.decode_error(int(word or 0))
    if info is None:
        return None
    ent = _norm(tab).get(int(info.site))
    res = {"cause": info.cause, "rank": info.rank, "site": info.site, "stage": None, "port": None,
           "producer": None, "consumers": []}
    if ent:
        res.update({k: ent.get(k) for k in ("stage", "port", "producer")})
        res["consumers"] = list(ent.get("consumers") or [])
    if info.cause == "peer_abort":
        res["text"] = f"rank {info.rank} stopped because a peer reported an error (site {info.site})"
    elif not ent:
        res["text"] = (f"{info.cause} on rank {info.rank} at site {info.site}, which the kernel's site table "
                       f"does not list (one site per port: mk_runtime/sites.py)")
    elif ent.get("role") == "allreduce":
        res["text"] = f"{info.cause} on rank {info.rank} in stage {ent['stage']}'s all-reduce ({ent.get('what')})"
    else:
        who = (f"stage {ent['stage']}" if ent.get("stage")
               else f"one of {', '.join(res['consumers']) or 'its consumers'}")
        src = f" (published by {ent['producer']})" if ent.get("producer") else ""
        res["text"] = (f"{info.cause} on rank {info.rank}: {who} waiting for port "
                       f"{ent.get('port')}{src}, site {info.site}")
    return res
