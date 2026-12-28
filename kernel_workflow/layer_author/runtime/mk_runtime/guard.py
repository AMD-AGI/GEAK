"""Deliverable guard (V3): framework version stamp + KV layout self-check, once per layer instance.

The adapter's one line (``roles/fusion_engineer.md``), right after its eligibility decision and before any state
(peer group, launcher) is built::

    from mk_runtime import guard
    ...
    if plan is None or not guard.admit(self, _KS, lambda: {"k_cache": kb, "v_cache": vb, ...},
                                       init=lambda: self._mk_init(...), group=lambda: <the TP cpu group>):
        return super().forward(...)
    return guard.call(self, _KS, lambda: self._mk_run(...), lambda: <the native forward>)

``admit`` reads ``<ks>/mk_guard.json`` (``schema mk.guard/1``, written by ``fuse_gate prepare`` / ``guard_retrofit``)
and ``<ks>/mk_kv_layout.json`` (the Contract's ``kv_write.layout``, R5) and, on the first call per layer instance:

1. **framework**: the installed framework (``importlib.metadata.version(name)``, the string Freeze recorded in
   ``meta.framework.version``) must equal the stamp's ``version`` exactly (no version in the stamp: the ``+g<hash>``
   commit prefixes must agree). Unknown = mismatch. ``MK_ALLOW_FRAMEWORK_MISMATCH=1`` (exactly ``"1"``) skips this
   comparison only -- for re-gating an old kernel on a new framework's UT; it is logged and recorded as ``skipped``;
2. **spec**: ``mk_guard.json`` and ``mk_kv_layout.json`` must agree: ``mk_kv_layout.json``'s ``kv_strides`` /
   ``v_strides`` / ``block_size`` / ``kv_fmt`` equal ``mk_guard.json`` ``kv_layout_record`` (the layout the kernel bakes
   in; every field, also a stride the kernel never multiplies), and the layout derived from ``mk_kv_layout.json``
   applied to ``mk_guard.json``'s tensor specs as if they were tensors; a ``support.json`` next to ``ks`` (a
   handback dir) must carry the same framework stamp and kv layout. Never skippable;
3. **layout**: every tensor the adapter passes (exactly the spec's names) against its spec: dtype, element size,
   rank, shape past dim 0, strides (dim 0 exact, or free with a minimum when the kernel takes the page stride at run
   time), alignment, ``block_size``; the K / V pools against the strides derived **at run time** from
   ``mk_kv_layout.json`` (mapping below); K and V in distinct buffers when the layout splits them. Never skippable.

4. **weights** (U5): every weight / buffer path the kernel reads, from ``mk_guard.json`` ``weights``
   (``[{path, dtype, shape, stride?}]``; ``path`` as the kernel names it: ``a.b.c`` attributes of the layer, or
   ``module.path|attr.chain``, e.g. ``ffn.experts.routed_experts|w13_weight.storage.data``) is resolved on the layer
   instance and its dtype / shape / strides compared with what the kernel was built for. A missing path (a renamed
   framework attribute) or any difference refuses. No ``weights`` key = ``undeclared`` (a pre-U5 spec: not checked,
   recorded). Never skippable;
4b. **backend** (2026-12-09): ``mk_guard.json`` ``backends`` (``{module path: facts}``, the module of every declared
   weight path) against ``backend_facts`` of the live module: the quant method class and the backend it picked
   (``BACKEND_QM_PROBES``: fp8 MoE ``fp8_backend`` / ``experts_cls`` / ``moe_kernel.fused_experts``, fp8 linear
   ``fp8_linear`` / ``use_bpreshuffle``, ``use_marlin``), ``aiter_bpreshuffled``, the parameters' ``is_shuffled``
   (aiter shuffles the fp8 MoE experts IN PLACE: shape / dtype / strides unchanged, so check 4 cannot see it).
   ``rocm_aiter_moe_enabled`` / ``use_rocm_aiter_moe``, the routed-experts module's ``rocm_aiter_fmoe_enabled``.
   Capability probes (attribute reads, class / enum names), no version strings; the live module is probed with the
   probe set the facts were recorded with (``backends_probes``; absent = ``BACKEND_PROBES_V1``), so a probe added
   later never turns an older record into a refusal. Any difference refuses, category ``backend``. The engagement
   line's ``backend`` key is ``ok``, the problem, or ``undeclared`` (a spec without ``backends``: an AITER / other
   MoE backend with the same weight shapes is NOT refused -- fuse_gate check / handback warn). ``moe_topk_order``
   (a kernel checked with ``MK_SORTED_MOE_TOPK=1``, the native top-k sorted): admitted when the live native router
   sorts (``moe_topk_order``: the harness patch / the router flag; module and flag names are data,
   ``moe_topk_order.router_modules`` / ``sorted_flags``, defaults MOE_TOPK_ROUTER / MOE_TOPK_SORTED_FLAGS) or the
   adapter declares
   ``MK_TOPK_ORDER_INDEPENDENT = True``; else refused, category ``backend``;
5. **init** (U5): with ``admit(..., init=fn)`` and every check above passed, ``fn()`` (the adapter's lazy state: peer
   group, weight tables, launcher) runs inside the guard. ANY exception (also a BaseException: the refusal is cached
   and the state undone before an interpreter exit is re-raised) refuses: the attributes ``fn`` added to the layer
   are removed and the ones it replaced or deleted are put back (``__dict__`` / ``_modules`` / ``_parameters`` /
   ``_buffers``; a tensor written in place cannot be undone, so an init must not write framework tensors) and the
   layer stays native for good (no retry). Under CUDA graph capture the first decision is deferred (``admit``
   returns False uncached: the state is built eagerly);
6. **first kernel call** (U5): ``guard.call(owner, ks, run, native)`` runs the kernel path; its FIRST call after
   admit is under the same rule (FlyDSL compiles / traces the kernel on its first launch): an exception undoes the
   init state, caches the refusal and returns ``native()``;
7. **peer** (U5): with ``admit(..., group=<TP cpu group or a callable returning it>)`` every decision above is
   collective (all-reduce MIN over the TP group after the checks, after init and after the first call): one rank
   refusing makes every rank native (the kernel's own cross-rank all-reduce never waits for a native rank); the
   ``rank`` and ``per_rank`` are then the TP rank. Without ``group`` the decision is per process (V3).

Any problem = a refusal, the KF way (spec §4.3, ``support.json`` refusals, ``fallback: native``): ``admit`` returns
False, the adapter runs ``super().forward`` and one ``[mk_guard] REFUSED ...`` line goes to stderr (framework: once
per process and kernel_src; layout: once per layer instance). ``MK_GUARD_STRICT=1`` raises ``GuardRefusal`` instead.

Engagement proof (U3.2): the first decision in a process (per kernel_src) prints ONE machine-readable stderr line
``[mk_guard] {json}`` (``engagement()``; a later layer instance whose event differs adds one more line, so a process
prints at most one ``engaged`` and one ``refused`` line per kernel_src). Its keys, in order:
``event`` (``engaged`` | ``refused``), ``rank`` (the TP rank with ``group``, else the global rank; int or null),
``pid``, ``framework`` (stamp name), ``installed``
(installed version or null), ``stamp`` (stamp version, else commit), ``framework_check`` (``match`` | ``skipped`` |
``mismatch`` | ``unknown``), ``spec`` / ``layout`` / ``weights`` (``ok`` or the reason; weights also ``undeclared``),
``init`` (``ok`` | ``none`` = no init hook | ``not_run`` = refused before it | the exception | ``refused`` = this rank's
init (W5: aborted before a collective) or first kernel call was refused only because another rank failed, see
``peer``), ``category`` (null or
the first failing check: ``framework`` | ``spec`` | ``layout`` | ``weights`` | ``init`` | ``peer``), ``reason`` (null or
``<category>: <text>``), ``fallback`` (``native`` when refused, else ``none``), ``owner``, ``ks``, ``global_rank``
(RANK / LOCAL_RANK / the global dist rank, or null), ``world`` (the TP size from ``group``, or null), ``peer``
(``none`` = no collective, ``ok`` = every TP rank agreed, or the reason another rank made this one refuse).
``category`` also takes ``peer``; a first-call failure is category ``init`` with ``init`` = ``first call: <exc>``
(a second line, ``refused``, after the ``engaged`` one).
``parse_engagement(log_text)`` reads them back: engaged / refused (with the category) / no line at all (the adapter
never ran the guard). An integrator requires the ``engaged`` line of every TP worker in the serving log.
``MK_GUARD_REPORT=<dir>`` writes every decision to ``<dir>/guard.rank<r>.pid<p>.json`` (``fuse_gate check`` records
it in gate.json ``guard.runtime``). Later calls are one dict lookup; only tensor metadata is read (no sync, graph
capture safe).

Mapping of ``mk_kv_layout.json`` to the tensors (``kv_strides`` / ``v_strides`` are element strides of the
physical buffer, the decode_attention template's and ``contract_stage.kv_elem_offsets``' addressing):

- the K cache tensor (``mk_guard.json`` tensor with ``role`` ``"k"``; ``"kv"`` when K and V share it) is
  ``[pages, ...]``: dim 0 is the page (``block_size`` positions; SGLang's token pool: one token row) and its stride
  must be ``kv_strides.page``. Inside one page the kernel addresses K[head h, position p, dim j] at element
  ``h*head + p*pos + j`` and V at ``v_offset`` past it (x-packed: ``contract_stage.kv_elem_offsets``), for
  ``h < kv_heads``, ``p < block_size``, ``j < qk`` (``< v``) -- ``kv_heads`` / ``qk`` / ``v`` from ``mk_guard.json``
  ``kv_dims`` (the Contract layout; mk_kv_layout.json does not carry them). The in-page element offsets the tensor
  holds (its dims past 0 with their strides) must **equal** that set for a K-only pool and **contain** it when V
  shares the page; with ``block_size > 1`` some dim must have size ``block_size`` and stride ``pos``;
- ``v_strides`` present (``{page, head, pos}``) = K and V split: the V tensor (``role`` ``"v"``) gets the same rule
  with ``v_strides`` and ``v`` dims, and it must be another buffer than K (``data_ptr`` differs);
- ``kv_fmt`` gives the element size and the dtypes (``fp8_e4m3fnuz``: ``torch.float8_e4m3fnuz`` or its
  ``torch.uint8`` storage view);
- the block table / ``req_to_token`` and layouts without a Contract ``kv_write`` (e.g. DSv4: ``mk_kv_layout.json``
  is only ``{cache, why}``) are checked against ``mk_guard.json`` ``tensors`` only (from ``facts/kv.json``: inner
  dims contiguous, ``stride[0]`` null = the kernel takes it at run time, at least ``min_stride0``).

``mk_guard.json`` tensor spec keys (all optional): ``dtype`` (list), ``elem_bytes``, ``dim``, ``tail_shape`` (shape past
dim 0), ``stride`` (every dim; null = free), ``page_stride`` (dim 0 only: a K / V pool without a canonical shape --
K and V sharing a page, x-packed K, MLA latent cache -- whose in-page offsets the layout check above covers),
``min_stride0``, ``align``, ``block_size`` with ``tokens_per_entry``, ``role`` (k / kv / v / block_table / cache),
``span`` (a Mamba-style state page, 2026-12-09: ``{bytes, states: [{dtype, shape, offset, bytes}], from}`` -- the
bytes of a page the kernel reads and the in-page layout of the states, apart from the page stride, which a server
pads up to the attention page; ``state_span_problems``: span <= page stride, the view's last dim anywhere from the
span to the page stride, and the framework's per-state views at ``from`` (e.g. ``self_attn.kv_cache``) exactly the
recorded dtype / shape / contiguous strides / page stride / page count / byte offset. The adapter's view:
``state_page_view(states, span)``. Without ``span``: the exact tail, as before).

D2 (one kernel_src for several deployments of the layer, e.g. plain decode and MTP verify with k): top-level
``spec_decode`` (``num_speculative_tokens``; 0 = a deployment without speculative decoding) and ``variants``:
``[{name, tensors, spec_decode}]`` more layouts; ``admit`` runs the kernel when the top-level ``tensors`` +
``spec_decode`` hold OR one variant's do (``variant_problems``; the decision records ``variant``). Written by
``fuse_gate.py guard-variants``.

W5 (guard gaps):

- **collectives during init**: while ``init`` (and ``connect``) runs with a ``group`` of world > 1 and
  ``torch.distributed`` already loaded, the guard interposes the ``torch.distributed`` collectives (``COLLECTIVES``:
  all_gather_object, all_gather, broadcast_object_list, broadcast, barrier, all_reduce, gather_object, ...; looked
  up as module attributes at call time, the way ``host.PeerGroup`` calls ``dist.all_gather_object``) **on the
  guard's group only** (the ``group=`` argument, keyword or positional, is that object; the default group None =
  WORLD counts only when WORLD is that object), plus the WORLD collective ``new_group`` (``WORLD_COLLECTIVES``; the
  stage launchers' ``new_group(backend="gloo")`` before their PeerGroup) when the guard's group spans WORLD (is
  WORLD, or has WORLD's size) and the call is not ``use_local_synchronization=True``. Each interposed call first
  runs ``_all_min(g, 1)``: a rank whose init failed before reaching a collective runs the post-init agreement ``_all_min(g, 0)``, which pairs with the
  others' pre-check, so every rank learns of the failure BEFORE any real collective and aborts its init
  (``category`` ``peer``, ``init`` ``refused``); a rank aborted by the interposer has agreed already and skips the
  post-init agreement. Every rank thus runs the same number of ``_all_min`` per collective slot. The originals are
  restored when the last concurrent init leaves (a process-wide refcount; the per-init context is thread-local, so
  another thread's collectives pass through). Not covered: a collective imported by name (``from
  torch.distributed import all_gather_object``), one on another group, a ``new_group`` when the TP group is
  smaller than WORLD (TP x DP: the other ranks are not in the agreement), or a rank failing INSIDE a real
  collective;
- **split init** (recommended for new kernels): ``admit(..., init=<local only: weights, scratch, launcher>,
  connect=<the collective part: PeerGroup>, group=)`` runs checks -> agree -> init -> agree -> connect -> agree
  (``connect`` is interposed too; a connect failure is ``init`` = ``connect: <exc>``);
- **IPC handles**: the ``mk_runtime.host`` groups an init created (``host.groups_since(mark)``; host is found in
  ``sys.modules`` as ``<this package>.host``, never imported here) are closed when that init fails, the agreement
  after it refuses, or the first kernel call is refused (after a device synchronize when torch is loaded and not
  capturing; on a first-call refusal also after a ``_all_min`` barrier, so no rank unmaps memory a peer's kernel may
  still read). Only a group nothing outside the refused init still reaches is closed (``_held``: a referrer walk;
  the discarded state, the failed init's frames and the registry do not count): a group a module-level cache holds
  (``_PEER``, ``_STATE[(width,)]``: shared by every layer) stays open for the next layer -- decision
  ``groups_kept``. ``host.PeerGroup.__init__`` itself closes what it opened before re-raising; a closed group is
  poisoned (its pointer attributes raise: a stale reuse is a Python error -> a refusal, never a launch);
- **tensors()**: a ``GuardRefusal`` raised by the adapter's ``tensors`` callable is a layout refusal that takes part
  in the agreement (the peers are not left waiting); it is re-raised after the refusal is cached;
- **weights read (gate time)**: ``MK_GUARD_RECORD_READS=1`` (``fuse_gate``'s GPU legs set it next to
  ``MK_GUARD_REPORT``): after an admitted init, every tensor reachable from what init added to the layer (dict /
  list / tuple / object ``__dict__``, depth ``RECORD_DEPTH``, at most ``RECORD_NODES`` objects) plus the integers an
  optional ``owner.mk_guard_pointers()`` returns (a device pointer table; never called under capture) is mapped by
  ``data_ptr`` range back to the layer's parameters / buffers / plain tensor attributes / declared paths:
  decision ``weights_read`` and ``weights_read_undeclared`` (record only);
- **assumption left**: ``_group_of`` failing (the ``group`` callable raising) refuses locally with no collective; it
  must fail on every rank alike (deterministic: the same framework call on each rank), else the others wait in the
  first agreement. Eligibility before ``admit`` must be rank-identical for the same reason.

Desc kernels (W1, ``mk.desc/1``, ``mk_runtime/desc.py``): ``mk_guard.json`` key ``desc`` = ``{abi, spec:
"mk_desc.json", shim: {framework, family, file}}`` (``file``: the vendored desc shim, ``mk_shims/<fw>/<family>.py``,
loaded by path; it imports framework classes lazily). Without the key every rule above is unchanged (same checks,
same engagement keys). With it:

- **framework**: the installed version must be one the shim covers -- ``shim.matches(<installed version>)``, else
  the version in the shim's ``VERSIONS`` list -- instead of equal to the stamp (``MK_ALLOW_FRAMEWORK_MISMATCH=1``
  still skips only this comparison). Then ``mk_guard.json`` ``numerics`` (the build's op_params, ``{"ar_round": ..,
  "ar_order": ..}``) must equal the shim's ``NATIVE`` declaration (``ar.round`` / ``ar.order``); a disagreement or a
  missing declaration refuses, category ``framework`` (never skipped). The shim / mk_desc.json themselves (loadable,
  same framework / family, ``VERSIONS`` or ``matches``, ``NATIVE``) are spec checks, and so is a missing
  ``numerics.ar_round`` when the shim declares ``NATIVE.ar.round`` and mk_desc.json ``supports.tp_world`` is not
  ``[1]`` (the comparison is never silently skipped);
- **layout**: ``admit(..., desc=<descriptor or a callable>)`` runs ``desc.validate(descriptor, mk_desc.json)`` next
  to the tensor checks (problems prefixed ``desc:``; no descriptor = refused); the tensor specs stay exact except the
  dims the kernel takes as build parameters (``null`` in ``mk_guard.json``). Freeing those dims is only safe for a
  kernel BUILT for the live descriptor, so an admission also needs ``(kernel_src, key_tag)`` in ``desc.variants()``
  once ``init`` ran (without ``init``: at the checks) -- else refused, category ``layout`` (``desc: layout <tag> was
  not built through desc.variant``); a kernel module imported directly keeps the Contract's constants;
- **later layouts**: a descriptor the adapter meets after admission (a new fingerprint) goes through
  ``relayout(owner, ks, desc, build, group)``: the same validate + build + variant check, agreed by every TP rank;
  any failure refuses the instance for good on every rank (never a per-rank native / kernel split); under capture
  native for that call;
- **engagement**: one more trailing key ``desc`` = ``ok <key_tag>`` or the problem;
- **handback**: ``support.json`` ``framework`` is the shim's range, a list ``[{name, versions, src_commits, shim}]``
  (each entry's name / shim / versions must be the vendored shim's); a list without the desc key is a spec problem.

Pure Python at import (no torch / flydsl): tensors are read through ``dtype``, ``shape``, ``stride()``,
``element_size()``, ``data_ptr()``.
"""

import contextlib
import enum
import importlib
import importlib.util
import inspect
import json
import os
import re
import sys
import threading
import time

SCHEMA = "mk.guard/1"
GUARD_FILE = "mk_guard.json"
KV_LAYOUT_FILE = "mk_kv_layout.json"
SUPPORT_FILE = "support.json"
ALLOW_ENV = "MK_ALLOW_FRAMEWORK_MISMATCH"   # "1": skip the framework comparison only (re-gating on a new UT)
STRICT_ENV = "MK_GUARD_STRICT"              # "1": raise GuardRefusal instead of falling back to native
REPORT_ENV = "MK_GUARD_REPORT"              # dir: guard.rank<r>.pid<p>.json with every decision
RECORD_ENV = "MK_GUARD_RECORD_READS"        # "1": record the weights an admitted init reads (gate time, W5)
POINTERS_HOOK = "mk_guard_pointers"         # optional owner method: device pointers the kernel reads (recording)
RECORD_DEPTH = 8                            # recursion depth of the recording walks
RECORD_NODES = 50000                        # objects visited per recording walk
COLLECTIVES = ("all_gather_object", "all_gather", "all_gather_into_tensor", "broadcast_object_list", "broadcast",
               "barrier", "monitored_barrier", "all_reduce", "reduce", "gather_object", "gather",
               "scatter_object_list", "scatter", "reduce_scatter", "reduce_scatter_tensor", "all_to_all",
               "all_to_all_single")         # torch.distributed collectives interposed during init (W5)
WORLD_COLLECTIVES = ("new_group",)  # WORLD collectives (every process calls them): interposed when g spans WORLD
_VERSION_RE = re.compile(r"\+g([0-9a-f]{7,40})")   # == freeze_plan.framework_info's
STAMP_KEYS = ("name", "version", "commit")         # what a server can compare (src_commit / image_digest: record)

KV_FMT_BYTES = {"bf16": 2, "fp16": 2, "fp8_e4m3fnuz": 1, "fp8_e4m3": 1}
KV_FMT_DTYPES = {"bf16": ("torch.bfloat16",), "fp16": ("torch.float16",),
                 "fp8_e4m3fnuz": ("torch.float8_e4m3fnuz", "torch.uint8"),
                 "fp8_e4m3": ("torch.float8_e4m3fn", "torch.uint8")}
KV_ROLES = ("k", "kv", "v")
KV_RECORD_KEYS = ("kv_strides", "v_strides", "block_size", "kv_fmt")   # mk_guard.json kv_layout_record
INPAGE_CAP = 1 << 22     # in-page offset sets beyond this many elements: page stride + block_size checks only
ENGAGE_TAG = "[mk_guard] "   # + one JSON object: the engagement line (U3.2)
ENGAGE_KEYS = ("event", "rank", "pid", "framework", "installed", "stamp", "framework_check", "spec", "layout",
               "weights", "backend", "init", "category", "reason", "fallback", "owner", "ks", "global_rank", "world", "peer")
CHECK_ORDER = ("framework", "spec", "layout", "weights", "backend", "init", "peer")
FIELD_CAP = 1200         # characters per reason field of the engagement line


class GuardRefusal(RuntimeError):
    """MK_GUARD_STRICT=1: the guard refused (framework / spec / layout)."""


_STATE = {"framework": {}, "specs": {}, "decisions": [], "logged": set(), "owners": {}}


def reset():
    """Forget every cached verdict (tests)."""
    for k in ("framework", "specs", "owners"):
        _STATE[k].clear()
    _STATE["decisions"].clear()
    _STATE["logged"].clear()


def status():
    """Every decision so far, plus the per-process framework verdicts."""
    return {"framework": {k: dict(v) for k, v in _STATE["framework"].items()},
            "decisions": [dict(d) for d in _STATE["decisions"]]}


def _flag(name):
    return os.environ.get(name, "") == "1"


def _log(key, line):
    if key in _STATE["logged"]:
        return
    _STATE["logged"].add(key)
    print(line, file=sys.stderr, flush=True)


def _rank():
    for k in ("RANK", "LOCAL_RANK"):
        if os.environ.get(k, "").isdigit():
            return int(os.environ[k])
    dist = getattr(sys.modules.get("torch"), "distributed", None)
    try:
        if dist is not None and dist.is_available() and dist.is_initialized():
            return int(dist.get_rank())
    except Exception:  # noqa: BLE001 -- the rank only names the report file
        pass
    return None


# ---------------------------------------------------------------------------
# framework
# ---------------------------------------------------------------------------

def _commit_of(version):
    m = _VERSION_RE.search(str(version or ""))
    return m.group(1) if m else None


# MKSLIM4-B: the attribute chains read off an imported framework module when its distribution has no metadata. DATA:
# mk_guard.json ``framework.version_attrs`` (a list of chains) replaces them for a framework that keeps its version
# elsewhere; these defaults (the Python convention) apply when it is absent (every task frozen before MKSLIM4).
VERSION_ATTRS = ("__version__", "version.__version__")


def _attr_or_none(obj, chain):
    """``obj.<chain>`` (dotted), None when any link is missing or raises (a renamed attribute never crashes)."""
    for part in str(chain).split("."):
        try:
            obj = getattr(obj, part, None)
        except Exception:  # noqa: BLE001 -- a property that raises: unreadable
            return None
        if obj is None:
            return None
    return obj


def _str_list(v):
    return isinstance(v, list) and bool(v) and all(isinstance(x, str) and x for x in v)


def installed_framework(name, version_attrs=None):
    """``{"name", "version", "commit", "how"}`` of the installed framework: ``importlib.metadata.version(name)`` (what
    Freeze recorded), else the first set one of ``version_attrs`` (attribute chains; default ``VERSION_ATTRS``) on
    the module when it is already imported. version None = unknown."""
    version, how = None, None
    data = _str_list(version_attrs)
    attrs = list(version_attrs) if data else list(VERSION_ATTRS)
    try:
        from importlib import metadata
        version, how = metadata.version(name), "importlib.metadata"
    except Exception:  # noqa: BLE001 -- PackageNotFoundError or a broken dist: try the module
        mod = sys.modules.get(name)
        v, got = None, None
        for chain in attrs:
            v = _attr_or_none(mod, chain)
            if v:
                got = chain
                break
        if isinstance(v, str) and v:
            version, how = v, (f"{name}.{got}" if data else f"{name}.__version__")    # default: the old label
    return {"name": name, "version": version, "commit": _commit_of(version), "how": how}


def _same_commit(a, b):
    a, b = str(a or "").lower(), str(b or "").lower()
    n = min(len(a), len(b))
    return n >= 7 and a[:n] == b[:n]


def check_framework(stamp, installed=None):
    """``{"status": match|mismatch|unknown|no_stamp, "installed", "stamp", "problems"}``. match iff the installed
    version equals the stamp's version (exact string); a stamp without a version compares the ``+g<hash>`` commits.
    Never compares src_commit (a source checkout, not the installed package)."""
    if not isinstance(stamp, dict) or not stamp.get("name"):
        return {"status": "no_stamp", "installed": None, "stamp": stamp,
                "problems": ["no framework stamp (mk_guard.json framework.name)"]}
    inst = installed if installed is not None else installed_framework(stamp["name"], stamp.get("version_attrs"))
    out = {"installed": inst, "stamp": {k: stamp.get(k) for k in STAMP_KEYS}}
    want = f"{stamp['name']} {stamp.get('version') or stamp.get('commit')}"
    if not inst.get("version"):
        return dict(out, status="unknown", problems=[f"installed {stamp['name']} version unknown; built for {want}"])
    if stamp.get("version"):
        ok = inst["version"] == stamp["version"]
    elif stamp.get("commit"):
        ok = _same_commit(inst.get("commit"), stamp["commit"])
    else:
        return dict(out, status="no_stamp", problems=[f"framework stamp of {stamp['name']} has no version / commit"])
    if ok:
        return dict(out, status="match", problems=[])
    return dict(out, status="mismatch",
                problems=[f"installed {stamp['name']} {inst['version']}, built and checked for {want}"])


# ---------------------------------------------------------------------------
# spec: mk_guard.json + mk_kv_layout.json (+ support.json of a handback)
# ---------------------------------------------------------------------------

def _read_json(path):
    try:
        with open(path) as fh:
            return json.load(fh), None
    except FileNotFoundError:
        return None, None
    except (OSError, ValueError) as e:
        return None, f"{os.path.basename(path)} unreadable ({e})"


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def derived_layout(kv_layout, guard):
    """The KV expectations derived from mk_kv_layout.json (``None`` when it has no ``kv_strides``: no Contract
    layout), with the dims (kv_heads / qk / v) from mk_guard.json ``kv_dims``. Returns (derived, problems)."""
    if not isinstance(kv_layout, dict) or not isinstance(kv_layout.get("kv_strides"), dict):
        return None, []
    problems = []
    st, vst = kv_layout["kv_strides"], kv_layout.get("v_strides")
    fmt, bs = kv_layout.get("kv_fmt"), kv_layout.get("block_size")
    if fmt not in KV_FMT_BYTES:
        problems.append(f"mk_kv_layout.json kv_fmt {fmt!r} is not one of {sorted(KV_FMT_BYTES)}")
    if not _is_int(bs) or bs < 1:
        problems.append(f"mk_kv_layout.json block_size {bs!r} is not an int >= 1")
    for k in ("page", "head", "pos", "v_offset"):
        if not _is_int(st.get(k)) or st[k] < 0:
            problems.append(f"mk_kv_layout.json kv_strides.{k} {st.get(k)!r} is not an int >= 0")
    split = isinstance(vst, dict)
    if split and not all(_is_int(vst.get(k)) and vst[k] >= 0 for k in ("page", "head", "pos")):
        problems.append(f"mk_kv_layout.json v_strides {vst!r} is not {{page, head, pos}} of ints >= 0")
    dims = (guard or {}).get("kv_dims") or {}
    for k in ("kv_heads", "qk", "v"):
        if not _is_int(dims.get(k)) or dims[k] < (0 if k == "v" else 1):
            problems.append(f"mk_guard.json kv_dims.{k} {dims.get(k)!r} missing: the K / V tensors cannot be "
                            f"derived from mk_kv_layout.json")
    if problems:
        return None, problems
    return {"kv_strides": dict(st), "v_strides": dict(vst) if split else None, "kv_fmt": fmt, "block_size": bs,
            "split": split, "kv_heads": dims["kv_heads"], "qk": dims["qk"], "v": dims["v"]}, []


def _kernel_offsets(d, role):
    """In-page element offsets the kernel addresses in the tensor of ``role`` (k / kv / v)."""
    H, B = d["kv_heads"], d["block_size"]
    if role == "v":
        s = d["v_strides"]
        return {h * s["head"] + p * s["pos"] + j for h in range(H) for p in range(B) for j in range(d["v"])}
    st = d["kv_strides"]
    out = set()
    for h in range(H):
        for p in range(B):
            base = h * st["head"] + p * st["pos"]
            if st.get("x"):
                x = st["x"]
                out.update(base + (j // x) * st["x_stride"] + j % x for j in range(d["qk"]))
                if not d["split"]:
                    out.update(h * st["head"] + st["v_offset"] + p * st["v_pos"] + j * st["v_dim"]
                               for j in range(d["v"]))
            else:
                out.update(base + j for j in range(d["qk"]))
                if not d["split"]:
                    out.update(base + st["v_offset"] + j for j in range(d["v"]))
    return out


def _tensor_offsets(shape, stride):
    """In-page element offsets of a tensor (its dims past 0), None beyond INPAGE_CAP."""
    n = 1
    for s in shape[1:]:
        n *= max(int(s), 0)
    if n > INPAGE_CAP:
        return None
    offs = {0}
    for size, st in zip(shape[1:], stride[1:]):
        offs = {o + i * int(st) for o in offs for i in range(int(size))}
    return offs


def _layout_problems(name, role, shape, stride, d, what):
    """``what`` (a tensor, or mk_guard.json's spec of it) of ``role`` against the layout ``d`` derived from
    mk_kv_layout.json."""
    probs = []
    if role == "v" and not d["split"]:
        return [f"{what} {name}: a V tensor, but mk_kv_layout.json has no v_strides (K and V share a page)"]
    s = d["v_strides"] if role == "v" else d["kv_strides"]
    if len(shape) < 2:
        return [f"{what} {name}: rank {len(shape)}, the KV layout needs [pages, ...]"]
    if stride[0] is None or int(stride[0]) != s["page"]:
        key = "v_strides.page" if role == "v" else "kv_strides.page"
        probs.append(f"{what} {name}: page stride {stride[0]} != mk_kv_layout.json {key} {s['page']}")
    if d["block_size"] > 1 and not any(int(sz) == d["block_size"] and st is not None and int(st) == s["pos"]
                                       for sz, st in zip(shape[1:], stride[1:])):
        probs.append(f"{what} {name}: no dim of size block_size {d['block_size']} with stride pos {s['pos']} "
                     f"(shape {list(shape)}, stride {list(stride)})")
    if any(x is None for x in stride[1:]):
        return probs + [f"{what} {name}: inner strides not fixed ({list(stride)})"]
    have = _tensor_offsets(shape, stride)
    if have is not None:
        want = _kernel_offsets(d, role)
        exact = role == "v" or d["split"]
        if (have != want) if exact else not want <= have:
            miss = sorted(want - have)[:4]
            extra = sorted(have - want)[:4] if exact else []
            key = "v_strides" if role == "v" else "kv_strides"
            probs.append(f"{what} {name}: inner layout (shape {list(shape)}, stride {list(stride)}) is not mk_kv_layout"
                         f".json {key} {s} for {d['kv_heads']} head(s) x {d['block_size']} position(s) x "
                         f"{d['v'] if role == 'v' else d['qk']} dims"
                         + (f"; kernel offsets not in the tensor {miss}" if miss else "")
                         + (f"; tensor offsets the kernel never reads {extra}" if extra else ""))
    return probs


def load_spec(ks):
    """The guard spec of kernel_src ``ks`` (cached per path): ``{"ks", "framework", "tensors", "kv_split",
    "derived", "kv_layout", "support", "problems"}``; ``problems`` are spec problems (missing / inconsistent files)."""
    ks = os.path.abspath(ks)
    if ks in _STATE["specs"]:
        return _STATE["specs"][ks]
    problems = []
    guard, err = _read_json(os.path.join(ks, GUARD_FILE))
    if err:
        problems.append(err)
    elif guard is None:
        problems.append(f"{GUARD_FILE} missing in {ks} (fuse_gate prepare / guard_retrofit writes it)")
    elif not isinstance(guard, dict) or guard.get("schema") != SCHEMA:
        problems.append(f"{GUARD_FILE} is not a {SCHEMA} document")
        guard = None
    guard = guard or {}
    kvl, err = _read_json(os.path.join(ks, KV_LAYOUT_FILE))
    if err:
        problems.append(err)
    derived, dp = derived_layout(kvl, guard)
    problems += dp
    tensors = guard.get("tensors") if isinstance(guard.get("tensors"), dict) else {}
    if guard and not tensors:
        problems.append(f"{GUARD_FILE} has no tensors")
    rec = guard.get("kv_layout_record")
    if derived is not None and not isinstance(rec, dict):
        problems.append(f"{GUARD_FILE} has no kv_layout_record (the layout the kernel was built against; fuse_gate "
                        f"prepare / guard_retrofit write it)")
    elif isinstance(rec, dict):
        have = kvl if isinstance(kvl, dict) else {}
        for k in KV_RECORD_KEYS:
            a, b = have.get(k), rec.get(k)
            if a == b:
                continue
            if isinstance(a, dict) and isinstance(b, dict):
                for f in sorted(set(a) | set(b)):
                    if a.get(f) != b.get(f):
                        problems.append(f"{KV_LAYOUT_FILE} {k}.{f} {a.get(f)!r} != the layout {GUARD_FILE} records "
                                        f"({b.get(f)!r}): the kernel was built against the record")
            else:
                problems.append(f"{KV_LAYOUT_FILE} {k} {a!r} != the layout {GUARD_FILE} records ({b!r}): the kernel "
                                f"was built against the record")
    if derived is not None:
        roles = {r: [n for n, t in tensors.items() if isinstance(t, dict) and t.get("role") == r] for r in KV_ROLES}
        kname = roles["k"] + roles["kv"]
        if len(kname) != 1:
            problems.append(f"mk_kv_layout.json has kv_strides: {GUARD_FILE} must name exactly one K cache tensor "
                            f"(role k / kv), has {kname}")
        if derived["split"] and len(roles["v"]) != 1:
            problems.append(f"mk_kv_layout.json has v_strides (K / V split): {GUARD_FILE} must name exactly one V "
                            f"cache tensor (role v), has {roles['v']}")
        if not derived["split"] and roles["v"]:
            problems.append(f"mk_kv_layout.json has no v_strides (K and V share a page) but {GUARD_FILE} names V "
                            f"tensors {roles['v']}")
        if guard.get("kv_split") is not None and bool(guard["kv_split"]) != derived["split"]:
            problems.append(f"{GUARD_FILE} kv_split {guard['kv_split']} != mk_kv_layout.json "
                            f"({'v_strides' if derived['split'] else 'no v_strides'})")
        for n, t in tensors.items():
            if not isinstance(t, dict) or t.get("role") not in KV_ROLES:
                continue
            if t.get("block_size") is not None and t["block_size"] != derived["block_size"]:
                problems.append(f"{GUARD_FILE} {n} block_size {t['block_size']} != mk_kv_layout.json block_size "
                                f"{derived['block_size']}")
            if t.get("dtype") and not set(t["dtype"]) & set(KV_FMT_DTYPES[derived["kv_fmt"]]):
                problems.append(f"{GUARD_FILE} {n} dtype {t['dtype']} is not mk_kv_layout.json kv_fmt "
                                f"{derived['kv_fmt']} {list(KV_FMT_DTYPES[derived['kv_fmt']])}")
            if isinstance(t.get("tail_shape"), list) and isinstance(t.get("stride"), list):
                problems += [f"mk_kv_layout.json and {GUARD_FILE} disagree: {p}" for p in _layout_problems(
                    n, t["role"], [1] + t["tail_shape"], t["stride"], derived, f"{GUARD_FILE} tensor")]
            else:
                # no canonical shape (shared / x-packed / latent page): dim 0 is all the spec pins
                s0 = t.get("page_stride", (t.get("stride") or [None])[0] if isinstance(t.get("stride"), list) else None)
                page = (derived["v_strides"] if t["role"] == "v" and derived["split"] else derived["kv_strides"])["page"]
                if s0 is not None and s0 != page:
                    problems.append(f"mk_kv_layout.json and {GUARD_FILE} disagree: {GUARD_FILE} {n} page stride "
                                    f"{s0} != mk_kv_layout.json {'v_strides' if t['role'] == 'v' else 'kv_strides'}"
                                    f".page {page}")
    # a handback dir: support.json next to kernel_src carries the same stamp / layout
    support, err = _read_json(os.path.join(os.path.dirname(ks), SUPPORT_FILE))
    if err:
        problems.append(err)
    if isinstance(support, dict) and ("framework" in support or "kv_layout" in support):
        sf, gf = support.get("framework") or {}, guard.get("framework") or {}
        if isinstance(sf, list):    # W1: a desc kernel's shim ranges (checked against the shim below)
            if "desc" not in guard:
                problems.append(f"support.json framework is a list (desc shim ranges) but {GUARD_FILE} has no desc")
        else:
            for k in STAMP_KEYS:
                if sf.get(k) != gf.get(k):
                    problems.append(f"support.json framework.{k} {sf.get(k)!r} != {GUARD_FILE} {gf.get(k)!r}")
        sl = support.get("kv_layout")
        if isinstance(sl, dict) and isinstance(kvl, dict):
            for k in sorted((set(sl) | set(kvl)) - {"why", "runtime_check", "note", "contract"}):
                if sl.get(k) != kvl.get(k):
                    problems.append(f"support.json kv_layout.{k} {sl.get(k)!r} != {KV_LAYOUT_FILE} {kvl.get(k)!r}")
            if "runtime_check" in sl and sl["runtime_check"] != (tensors or None):
                problems.append(f"support.json kv_layout.runtime_check != {GUARD_FILE} tensors")
    weights = guard.get("weights") if "weights" in guard else None
    if weights is not None:
        weights, wp = _weight_specs(weights)
        problems += wp
    for n, t in list(tensors.items()) + [(f"variant {v.get('name')}: {n}", t) for v in (
            guard.get("variants") if isinstance(guard.get("variants"), list) else []) if isinstance(v, dict)
            for n, t in (v.get("tensors") if isinstance(v.get("tensors"), dict) else {}).items()]:
        if isinstance(t, dict) and t.get("span") is not None:
            problems += span_problems(n, t["span"])
    backends = guard.get("backends") if "backends" in guard else None
    if backends is not None and not (isinstance(backends, dict) and all(
            isinstance(k, str) and isinstance(v, dict) for k, v in backends.items())):
        problems.append(f"{GUARD_FILE} backends is not {{module path: {{probe: value}}}}")
        backends = {}
    probes = guard.get("backends_probes")
    if probes is not None:
        problems += probes_problems(probes)
    topk = guard.get("moe_topk_order")
    if topk is not None and not isinstance(topk, dict):
        problems.append(f"{GUARD_FILE} moe_topk_order is not an object")
    elif isinstance(topk, dict):
        for k in TOPK_DATA_KEYS:     # MKSLIM4-B: optional data; malformed refuses (never a silent default)
            if k in topk and not _str_list(topk[k]):
                problems.append(f"{GUARD_FILE} moe_topk_order.{k} is not a non-empty list of str")
    gfw = guard.get("framework")
    if isinstance(gfw, dict) and "version_attrs" in gfw and not _str_list(gfw["version_attrs"]):
        problems.append(f"{GUARD_FILE} framework.version_attrs is not a non-empty list of str")
    spec = {"ks": ks, "framework": guard.get("framework"), "tensors": tensors, "kv_split": guard.get("kv_split"),
            "derived": derived, "kv_layout": kvl, "support": bool(isinstance(support, dict)), "weights": weights,
            "backends": backends, "backends_probes": probes if not probes_problems(probes or BACKEND_PROBES) else None,
            "moe_topk_order": topk, "problems": problems}
    if "spec_decode" in guard:  # D1: a kernel frozen on target_verify (MTP) batches; absent = unchanged
        sd = guard.get("spec_decode")
        if not isinstance(sd, dict) or not _is_int(sd.get("num_speculative_tokens")):
            problems.append(f"{GUARD_FILE} spec_decode has no integer num_speculative_tokens")
        else:
            spec["spec_decode"] = dict(sd)
    if "variants" in guard:  # D2: one kernel_src for several deployments (plain decode / MTP verify with k)
        spec["variants"] = _variant_specs(guard.get("variants"), derived, problems)
    if "desc" in guard:     # W1: a desc kernel (mk.desc/1); absent = the V3 spec, unchanged
        spec["desc"] = _desc_spec(ks, guard)
        problems += spec["desc"]["problems"]
        if isinstance(support, dict) and isinstance(support.get("framework"), list):
            problems += _desc_support_problems(support["framework"], spec["desc"])
    _STATE["specs"][ks] = spec
    return spec


# ---------------------------------------------------------------------------
# tensors
# ---------------------------------------------------------------------------

def _variant_specs(raw, derived, problems):
    """D2: ``mk_guard.json`` ``variants`` -- more deployment layouts the same kernel_src runs, each
    ``{name, tensors, spec_decode?}`` (``tensors`` as the top-level key, ``spec_decode`` as the top-level one;
    ``num_speculative_tokens`` 0 = a deployment without speculative decoding). ``admit`` admits a call whose
    tensors and deployment k satisfy the top-level spec OR one variant (``variant_problems``). Variants are not
    supported next to a Contract kv layout (mk_kv_layout.json ``kv_strides``): a problem, never skipped."""
    out = []
    if not isinstance(raw, list) or not raw:
        problems.append(f"{GUARD_FILE} variants is not a non-empty list")
        return out
    if derived is not None:
        problems.append(f"{GUARD_FILE} variants next to a Contract kv layout (mk_kv_layout.json kv_strides) are not "
                        f"supported")
        return out
    for i, v in enumerate(raw):
        name = v.get("name") if isinstance(v, dict) and isinstance(v.get("name"), str) else f"variant{i}"
        if not isinstance(v, dict) or not isinstance(v.get("tensors"), dict) or not v["tensors"]:
            problems.append(f"{GUARD_FILE} variants[{i}] ({name}) has no tensors")
            continue
        ent = {"name": name, "tensors": v["tensors"]}
        if "spec_decode" in v:
            sd = v.get("spec_decode")
            if not isinstance(sd, dict) or not _is_int(sd.get("num_speculative_tokens")):
                problems.append(f"{GUARD_FILE} variants[{i}] ({name}) spec_decode has no integer "
                                f"num_speculative_tokens")
                continue
            ent["spec_decode"] = dict(sd)
        out.append(ent)
    return out


def variant_problems(owner, tensors, spec):
    """D2: (problems, variant) of the adapter's ``tensors`` against the top-level spec (``check_kv_layout`` +
    ``spec_decode_problems``), else the first ``variants`` entry they satisfy: ``([], name)``; ``variant`` is None
    for the top-level spec. Refused: the top-level problems plus every variant's, prefixed with its name."""
    p = (check_kv_layout(tensors, spec) + state_problems(owner, tensors, spec.get("tensors"))
         + spec_decode_problems(owner, spec.get("spec_decode")))
    vs = spec.get("variants") or []
    if not p or not vs:
        return p, None
    out = list(p)
    for v in vs:
        pv = (check_kv_layout(tensors, dict(spec, tensors=v["tensors"])) + state_problems(owner, tensors, v["tensors"])
              + spec_decode_problems(owner, v.get("spec_decode")))
        if not pv:
            return [], v["name"]
        out += [f"variant {v['name']}: {x}" for x in pv]
    return out, None


def _meta(t):
    return (str(t.dtype), [int(x) for x in t.shape], [int(x) for x in t.stride()], int(t.element_size()),
            int(t.data_ptr()))


def check_tensor(name, t, spec):
    """Problems of tensor ``t`` against its ``mk_guard.json`` spec (metadata only)."""
    try:
        dtype, shape, stride, es, ptr = _meta(t)
    except Exception as e:  # noqa: BLE001 -- not a tensor
        return [f"{name}: not a tensor ({type(t).__name__}: {e})"]
    p = []
    if spec.get("dtype") and dtype not in spec["dtype"]:
        p.append(f"{name}: dtype {dtype}, spec {spec['dtype']}")
    if spec.get("elem_bytes") is not None and es != spec["elem_bytes"]:
        p.append(f"{name}: element size {es}, spec {spec['elem_bytes']}")
    tail = spec.get("tail_shape")
    dim = spec.get("dim") if spec.get("dim") is not None else (len(tail) + 1 if isinstance(tail, list) else None)
    span = _span_bytes(spec)
    # a state page with a declared span (``span``): the view's last dim may cover the whole (padded) page -- any
    # size from the span up to the page stride -- with the dims before it as the spec has them
    free_last = (span is not None and isinstance(tail, list) and tail and len(shape) == len(tail) + 1
                 and shape[1:-1] == list(tail[:-1]) and es * shape[-1] >= span
                 and (not stride or shape[-1] <= stride[0]))
    if dim is not None and len(shape) != dim:
        p.append(f"{name}: rank {len(shape)} (shape {shape}), spec {dim}")
    elif isinstance(tail, list) and shape[1:] != list(tail) and not free_last:
        p.append(f"{name}: shape {shape}, spec [*, {', '.join(map(str, tail))}]"
                 + (f" (last dim: the span {span} B up to the page stride)" if span is not None else ""))
    want = spec.get("stride")
    if isinstance(want, list):
        if free_last and len(want) == len(stride):
            # the dims past 0 of a whole-page view are as contiguous as the span's: the size-1 dims take the last
            # dim's extent as their stride (torch's contiguous strides of [n, 1, 1, X])
            want = [want[0]] + [w if (w is None or i == len(want) - 1 or shape[i] != 1) else stride[i]
                                for i, w in enumerate(want) if i > 0]
        if len(want) != len(stride):
            p.append(f"{name}: stride {stride}, spec {want}")
        else:
            bad = [i for i, (w, h) in enumerate(zip(want, stride)) if w is not None and w != h]
            if bad:
                p.append(f"{name}: stride {stride}, spec {want} (dim {bad[0]})")
    if spec.get("page_stride") is not None and (not stride or stride[0] != spec["page_stride"]):
        p.append(f"{name}: page stride {stride[0] if stride else None}, spec page_stride {spec['page_stride']}")
    if spec.get("min_stride0") is not None and stride and stride[0] < spec["min_stride0"]:
        p.append(f"{name}: page stride {stride[0]} < {spec['min_stride0']} (one page of {tail})")
    if spec.get("align") and ptr % int(spec["align"]):
        p.append(f"{name}: data_ptr {ptr:#x} not {spec['align']}-byte aligned")
    tpe = spec.get("tokens_per_entry")
    if spec.get("block_size") is not None and tpe and len(shape) >= 2 and shape[1] * tpe != spec["block_size"]:
        p.append(f"{name}: {shape[1]} entries x {tpe} token(s) per page, spec block_size {spec['block_size']}")
    return p


def _span_bytes(spec):
    """The ``span`` bytes of a state page spec (None without a valid ``span``)."""
    sp = spec.get("span") if isinstance(spec, dict) else None
    b = sp.get("bytes") if isinstance(sp, dict) else None
    return b if _is_int(b) and b > 0 else None


def _contig_strides(shape):
    st, acc = [], 1
    for x in reversed(list(shape)):
        st.append(acc)
        acc *= int(x)
    return st[::-1]


def span_problems(name, span, raw=None):
    """Spec problems of a ``span`` record (``{bytes, states: [{dtype, shape, offset, bytes?}], from}``); with ``raw``
    (the adapter's tensor) also its page stride against the span."""
    if not isinstance(span, dict):
        return [f"{GUARD_FILE} {name} span is not an object"]
    p = []
    sts = span.get("states")
    if not _is_int(span.get("bytes")) or span["bytes"] < 1:
        p.append(f"{GUARD_FILE} {name} span.bytes {span.get('bytes')!r} is not an int >= 1")
    if not isinstance(span.get("from"), str) or not span["from"]:
        p.append(f"{GUARD_FILE} {name} span.from (the module attribute holding the framework's per-state views, "
                 f"e.g. self_attn.kv_cache) is missing")
    if not isinstance(sts, list) or not sts:
        p.append(f"{GUARD_FILE} {name} span.states is not a non-empty list")
        return p
    for i, st in enumerate(sts):
        if not (isinstance(st, dict) and isinstance(st.get("dtype"), str) and isinstance(st.get("shape"), list)
                and all(_is_int(x) for x in st["shape"]) and _is_int(st.get("offset")) and st["offset"] >= 0
                and _is_int(st.get("bytes")) and st["bytes"] >= 0):
            p.append(f"{GUARD_FILE} {name} span.states[{i}] is not {{dtype, shape, offset, bytes}}")
        elif _is_int(span.get("bytes")) and st["offset"] + st["bytes"] > span["bytes"]:
            p.append(f"{GUARD_FILE} {name} span.states[{i}] ends at {st['offset'] + st['bytes']} past span.bytes "
                     f"{span['bytes']}")
    return p


def state_span_problems(owner, name, raw, spec):
    """Layout problems of the state page ``raw`` (the adapter's ``[pages, ..., X]`` byte view, its stride(0) the
    framework's page stride) of a spec with ``span``: the span fits in one page, and the framework's own per-state
    views (``span.from`` on the layer, e.g. ``self_attn.kv_cache`` = MambaBase.bind_kv_cache's tuple) are exactly the
    contracted in-page layout: per state dtype, shape past dim 0, contiguous inner strides, the same page stride and
    page count as ``raw``, and its byte offset from ``raw``'s first page. A page LARGER than the span (vLLM's hybrid
    allocator pads the state page to the attention page) is fine; another in-page layout is refused."""
    span = spec.get("span")
    p = span_problems(name, span)
    if p:
        return p
    try:
        _, shape, stride, es, base = _meta(raw)
    except Exception:  # noqa: BLE001 -- reported by check_tensor
        return []
    if not stride or not shape:
        return []
    page = int(stride[0]) * es
    if page < span["bytes"]:
        p.append(f"{name}: page stride {page} B < the kernel's span {span['bytes']} B")
    views, miss = resolve_path(owner, span["from"])
    if miss:
        return p + [f"{name}: in-page layout: {miss}"]
    if not isinstance(views, (list, tuple)) or len(views) != len(span["states"]):
        return p + [f"{name}: in-page layout: {span['from']} is {type(views).__name__}"
                    f"{' of ' + str(len(views)) if isinstance(views, (list, tuple)) else ''}, the kernel was built "
                    f"for {len(span['states'])} state view(s)"]
    for i, (v, want) in enumerate(zip(views, span["states"])):
        try:
            vd, vs, vst, ves, vp = _meta(v)
        except Exception as e:  # noqa: BLE001
            p.append(f"{name}: in-page layout: {span['from']}[{i}] is not a tensor ({type(v).__name__}: {e})")
            continue
        what = f"{name}: in-page layout: {span['from']}[{i}]"
        if vd != want["dtype"]:
            p.append(f"{what} dtype {vd}, built for {want['dtype']}")
        if vs[1:] != list(want["shape"]):
            p.append(f"{what} shape {vs}, built for [*, {', '.join(map(str, want['shape']))}]")
        elif vst[1:] != _contig_strides(want["shape"]):
            p.append(f"{what} inner strides {vst[1:]} not contiguous")
        if vs and vs[0] != shape[0]:
            p.append(f"{what} {vs[0]} pages, the state page view has {shape[0]}")
        if vst and int(vst[0]) * ves != page:
            p.append(f"{what} page stride {int(vst[0]) * ves} B != the state page's {page} B")
        if vp - base != want["offset"]:
            p.append(f"{what} at byte {vp - base} of the page, built for {want['offset']}")
    return p


def state_problems(owner, tensors, want):
    """``state_span_problems`` of every tensor spec in ``want`` that declares a ``span`` (none: [])."""
    p = []
    if not isinstance(tensors, dict):
        return p
    for n, s in (want or {}).items():
        if isinstance(s, dict) and s.get("span") is not None and n in tensors:
            p += state_span_problems(owner, n, tensors[n], s)
    return p


def state_layout(views):
    """The in-page layout of a state cache from the framework's per-state views (``MambaBase.bind_kv_cache``'s
    tuple): ``[{dtype, shape (past dim 0), offset (bytes from the first view's page start), bytes}]`` -- what a
    capture records (facts/kv.json ``state_layout``) and ``fuse_gate`` turns into ``span``."""
    base = int(views[0].data_ptr())
    out = []
    for v in views:
        n = 1
        for x in list(v.shape)[1:]:
            n *= int(x)
        out.append({"dtype": str(v.dtype), "shape": [int(x) for x in list(v.shape)[1:]],
                    "offset": int(v.data_ptr()) - base, "bytes": n * int(v.element_size())})
    return out


def state_page_view(states, span_bytes):
    """Adapter helper: the guard / kernel view of a state cache -- ``[pages, 1, 1, span_bytes]`` int8 over the
    framework's per-state views ``states`` (``self_attn.kv_cache``: their first view starts the page), with the
    framework's page stride as stride(0). Never ``[pages, 1, 1, page stride]``: a padded page (vLLM's hybrid
    allocator) would then not equal the span, and the last page would run past the storage."""
    import torch
    first = states[0]
    b = first.view(torch.int8)
    page = int(first.stride(0)) * first.element_size()
    if page < int(span_bytes):
        raise GuardRefusal(f"state page stride {page} B < the kernel's span {span_bytes} B")
    return b.as_strided((int(first.shape[0]), 1, 1, int(span_bytes)), (page, int(span_bytes), int(span_bytes), 1),
                        b.storage_offset())


def check_kv_layout(tensors, spec):
    """Problems of the adapter's tensors (``{name: tensor}``) against a ``load_spec`` result: exactly the spec's
    names, each against its mk_guard.json spec, the K / V pools against mk_kv_layout.json, K / V split."""
    want = spec.get("tensors") or {}
    if not isinstance(tensors, dict):
        return [f"the adapter passed {type(tensors).__name__}, not a dict of tensors"]
    p = []
    missing, extra = sorted(set(want) - set(tensors)), sorted(set(tensors) - set(want))
    if missing:
        p.append(f"tensors in {GUARD_FILE} the adapter did not pass: {missing}")
    if extra:
        p.append(f"tensors the adapter passed that {GUARD_FILE} does not cover: {extra}")
    d = spec.get("derived")
    for n in sorted(set(want) & set(tensors)):
        s, t = want[n] or {}, tensors[n]
        got = check_tensor(n, t, s)
        p += got
        if d is not None and s.get("role") in KV_ROLES:
            try:
                dtype, shape, stride, es, _ = _meta(t)
            except Exception:  # noqa: BLE001 -- reported by check_tensor
                continue
            if dtype not in KV_FMT_DTYPES[d["kv_fmt"]] or es != KV_FMT_BYTES[d["kv_fmt"]]:
                p.append(f"{n}: dtype {dtype} ({es} B), mk_kv_layout.json kv_fmt {d['kv_fmt']}")
            p += _layout_problems(n, s["role"], shape, stride, d, "tensor")
    if d is not None and d["split"]:
        k = next((n for n, s in want.items() if (s or {}).get("role") in ("k", "kv")), None)
        v = next((n for n, s in want.items() if (s or {}).get("role") == "v"), None)
        if k in tensors and v in tensors:
            try:
                if int(tensors[k].data_ptr()) == int(tensors[v].data_ptr()):
                    p.append(f"{k} and {v} are one buffer (data_ptr {int(tensors[k].data_ptr()):#x}); "
                             f"mk_kv_layout.json splits K and V (v_strides)")
            except Exception:  # noqa: BLE001 -- reported by check_tensor
                pass
    return list(dict.fromkeys(p))


# ---------------------------------------------------------------------------
# weights (U5): the paths the kernel reads, resolved on the layer at adapter init
# ---------------------------------------------------------------------------

_MISSING = object()


def _weight_specs(raw):
    """mk_guard.json ``weights`` -> (list of specs, spec problems)."""
    if not isinstance(raw, list):
        return [], [f"{GUARD_FILE} weights is not a list of {{path, dtype, shape, stride?}}"]
    out, problems = [], []
    for i, w in enumerate(raw):
        if not isinstance(w, dict) or not isinstance(w.get("path"), str) or not w["path"].strip():
            problems.append(f"{GUARD_FILE} weights[{i}] has no path")
            continue
        for k in ("shape", "stride"):
            if w.get(k) is not None and not (isinstance(w[k], list) and all(x is None or _is_int(x) for x in w[k])):
                problems.append(f"{GUARD_FILE} weights[{i}] {w['path']}: {k} {w[k]!r} is not a list of ints")
        out.append(w)
    return out, problems


def resolve_path(owner, path):
    """``(value, problem)`` of a weight path on the layer: ``a.b.c`` (attributes; a ``|`` splits the module path from
    an attribute chain of that module, both are attribute walks). A missing attribute, or None, is a problem."""
    obj, walked = owner, []
    for part in str(path).replace("|", ".").split("."):
        if not part:
            return None, f"{path}: empty path component"
        try:
            nxt = getattr(obj, part, _MISSING)
        except Exception as e:  # noqa: BLE001 -- a property that raises: the path cannot be read
            return None, f"{path}: reading {part!r} raised {type(e).__name__}: {e}"
        if nxt is _MISSING or nxt is None:
            where = ".".join(walked) or "<layer>"
            return None, (f"{path}: missing ({type(obj).__name__} at {where} has no {part!r}; the installed framework "
                          f"holds this weight elsewhere)")
        walked.append(part)
        obj = nxt
    return obj, None


def check_weight(spec, t):
    """Problems of the tensor at ``spec['path']`` against ``spec`` (dtype / shape / stride; metadata only)."""
    path = spec["path"]
    try:
        dtype, shape, stride = str(t.dtype), [int(x) for x in t.shape], [int(x) for x in t.stride()]
    except Exception as e:  # noqa: BLE001 -- not a tensor
        return [f"{path}: not a tensor ({type(t).__name__}: {e})"]
    p = []
    want = spec.get("dtype")
    if want:
        wants = [want] if isinstance(want, str) else list(want)
        if dtype not in wants:
            p.append(f"{path}: dtype {dtype}, built for {wants[0] if len(wants) == 1 else wants}")
    if isinstance(spec.get("shape"), list) and shape != [int(x) for x in spec["shape"]]:
        p.append(f"{path}: shape {shape}, built for {spec['shape']}")
    ws = spec.get("stride")
    if isinstance(ws, list):
        if len(ws) != len(stride) or any(w is not None and w != h for w, h in zip(ws, stride)):
            p.append(f"{path}: stride {stride}, built for {ws}")
    return p


def check_weights(owner, specs, rank=None):
    """Problems of every declared weight path on the layer ``owner`` (``mk_guard.json`` ``weights``); a rank-specific
    ``per_rank[<rank>]`` entry overrides dtype / shape / stride. ``rank`` is the TP rank (``layer_weights/rank<r>``
    is indexed by it; ``admit`` passes its group's rank); None = ``_rank()`` (RANK / LOCAL_RANK / the global rank)."""
    p, r = [], (_rank() if rank is None else rank)
    for s in specs or []:
        pr = (s.get("per_rank") or {}).get(str(r)) if r is not None and isinstance(s.get("per_rank"), dict) else None
        s = dict(s, **pr) if isinstance(pr, dict) else s
        t, miss = resolve_path(owner, s["path"])
        p += [miss] if miss else check_weight(s, t)
    return p


# ---------------------------------------------------------------------------
# backends: the native sub-modules' kernel backends whose numerics / weight layout the kernel bakes in
# ---------------------------------------------------------------------------

# capability probes (attribute chains the framework sets when it picks a backend; no version strings). On the
# module's ``quant_method``: vLLM's fp8 fused-MoE oracle (``fp8_backend``: Fp8MoeBackend TRITON / AITER / ...,
# ``experts_cls``, the built ``moe_kernel.fused_experts``) and fp8 linear (``fp8_linear``: the scaled-mm kernel,
# its ``use_bpreshuffle``). On the module: ``aiter_bpreshuffled`` (aiter's B-preshuffled block-scaled linear). On the
# module's own parameters / buffers: ``is_shuffled`` (aiter's shuffle_weights: the fp8 MoE experts are shuffled IN
# PLACE, same shape / dtype / strides, so the weights check cannot see it).
BACKEND_QM_PROBES = ("fp8_backend", "experts_cls", "moe_kernel.fused_experts", "fp8_linear",
                     "fp8_linear.use_bpreshuffle", "use_marlin", "rocm_aiter_moe_enabled", "use_rocm_aiter_moe")
# ``rocm_aiter_fmoe_enabled``: vLLM's routed-experts module (FusedMoEConfig.rocm_aiter_fmoe_enabled) -- names the
# AITER fused MoE even where the quant method exposes no backend field
BACKEND_MODULE_FLAGS = ("aiter_bpreshuffled", "rocm_aiter_fmoe_enabled")
BACKEND_TENSOR_FLAGS = ("is_shuffled",)
# the probe set a spec's facts were recorded with (mk_guard.json ``backends_probes``): the guard probes the live
# module with THAT set, so a probe added later never turns an older record into a refusal. A spec without
# ``backends_probes`` was recorded with the first set (BACKEND_PROBES_V1).
BACKEND_PROBES = {"quant_method": list(BACKEND_QM_PROBES), "module": list(BACKEND_MODULE_FLAGS),
                  "tensor": list(BACKEND_TENSOR_FLAGS)}
BACKEND_PROBES_V1 = {"quant_method": ["fp8_backend", "experts_cls", "moe_kernel.fused_experts", "fp8_linear",
                                      "fp8_linear.use_bpreshuffle", "use_marlin"],
                     "module": ["aiter_bpreshuffled"], "tensor": ["is_shuffled"]}
# facts that name a backend (a module whose facts hold none of these beyond ``quant_method`` cannot tell AITER from
# Triton: fuse_gate reports it, backends_unidentified)


def _backend_value(v):
    """A probe value as JSON: an enum member -> its name, a class -> its name, a scalar as is, any other object ->
    its class name."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, type):
        return v.__name__
    if isinstance(v, enum.Enum):
        return v.name
    return type(v).__name__


def _chain(obj, chain):
    for part in chain.split("."):
        try:
            obj = getattr(obj, part, _MISSING)
        except Exception:  # noqa: BLE001 -- a property that raises: not probed
            return _MISSING
        if obj is _MISSING:
            return _MISSING
    return obj


def probes_problems(probes):
    """Problems of a ``backends_probes`` record (``{quant_method, module, tensor}``: lists of str)."""
    if not (isinstance(probes, dict) and set(probes) == set(BACKEND_PROBES)
            and all(isinstance(v, list) and all(isinstance(x, str) for x in v) for v in probes.values())):
        return [f"{GUARD_FILE} backends_probes is not {{quant_method, module, tensor: [str]}}"]
    return []


def backend_facts(module, probes=None):
    """The backend facts of one module: ``{"quant_method": <class>, "quant_method.<probe>": .., <flag>: ..,
    "<param>.is_shuffled": ..}`` (keys only for what the module has; {} for a plain module). Pure attribute reads.
    ``probes``: the probe set (default BACKEND_PROBES, the current one)."""
    pr = probes or BACKEND_PROBES
    out = {}
    qm = getattr(module, "quant_method", None)
    if qm is not None:
        out["quant_method"] = type(qm).__name__
        for c in pr["quant_method"]:
            v = _chain(qm, c)
            if v is not _MISSING:
                out[f"quant_method.{c}"] = _backend_value(v)
    for f in pr["module"]:
        v = _chain(module, f)
        if v is not _MISSING and v is not None:
            out[f] = _backend_value(v)
    for kind in ("_parameters", "_buffers"):
        d = getattr(module, kind, None)
        for n, t in (d.items() if isinstance(d, dict) else ()):
            for f in pr["tensor"]:
                v = getattr(t, f, None) if t is not None else None
                if v:
                    out[f"{n}.{f}"] = _backend_value(v)
    return out


def layer_backends(layer, probes=None):
    """``{module path: backend_facts}`` of every sub-module of ``layer`` (``""`` = the layer) with non-empty facts:
    what a capture records (layer_weights/rank<r>.json ``backends``, ``backends_complete``: a module not listed had
    none)."""
    out = {}
    mods = layer.named_modules() if callable(getattr(layer, "named_modules", None)) else [("", layer)]
    for n, m in mods:
        f = backend_facts(m, probes)
        if f:
            out[n] = f
    return out


def backend_record(layer, probes=None):
    """``{"probes": <probe set>, "backends": layer_backends(layer, <probe set>)}``: the file ``guard_retrofit
    --backends`` / ``fuse_gate guard-variants --backends`` read (the probe set travels with the facts). ``probes``:
    a framework build whose backend attributes have other names records with its own set (DATA, MKSLIM4-B; the check
    then probes the live module with exactly that set); default ``BACKEND_PROBES``."""
    if probes is not None and probes_problems(probes):
        raise ValueError(probes_problems(probes)[0])
    pr = probes or BACKEND_PROBES
    return {"probes": {k: list(v) for k, v in pr.items()}, "backends": layer_backends(layer, pr)}


# MKSLIM4-B: where the live native router is and which of its flags means "sorts its top-k" are DATA:
# mk_guard.json ``moe_topk_order.router_modules`` (module names, looked up in sys.modules) and
# ``moe_topk_order.sorted_flags`` (attribute chains on such a module; truthy = sorted). These defaults (the vLLM
# 0.32 / 0.34 grouped top-k router and its VLLM_BATCH_INVARIANT read) apply when the record has none (every task
# frozen before MKSLIM4). The harness patch's own mark (``_mk_sorted_topk is True``) is checked on every module.
MOE_TOPK_ROUTER = "vllm.model_executor.layers.fused_moe.router.grouped_topk_router"
MOE_TOPK_SORTED_FLAGS = ("envs.VLLM_BATCH_INVARIANT",)
TOPK_DATA_KEYS = ("router_modules", "sorted_flags")
TOPK_DECLARATION = "MK_TOPK_ORDER_INDEPENDENT"


def moe_topk_order(owner, record=None):
    """mk_guard.json ``moe_topk_order`` (a kernel frozen and checked with the native MoE top-k sorted,
    ``MK_SORTED_MOE_TOPK=1``): ``("sorted", None)`` when the live native router sorts its top-k (the harness's
    ``cases_vllm.sorted_moe_topk`` patch, ``_mk_sorted_topk``, or vLLM's ``VLLM_BATCH_INVARIANT`` read by the router
    module), ``("declared", None)`` when the adapter states its output does not depend on the native top-k order
    (``MK_TOPK_ORDER_INDEPENDENT = True`` on the adapter class or its module: e.g. the kernel runs its own router and
    expert sum), else ``("refused", problem)``. Capability probes, no version strings. ``record``: the mk_guard.json
    ``moe_topk_order`` object; its ``router_modules`` / ``sorted_flags`` (data) replace the defaults
    ``MOE_TOPK_ROUTER`` / ``MOE_TOPK_SORTED_FLAGS``; a module or flag that is absent reads as not sorted (fail
    closed)."""
    for o in (type(owner), sys.modules.get(getattr(type(owner), "__module__", ""), None)):
        if o is not None and getattr(o, TOPK_DECLARATION, None) is True:
            return "declared", None
    rec = record if isinstance(record, dict) else {}
    mods = rec["router_modules"] if _str_list(rec.get("router_modules")) else [MOE_TOPK_ROUTER]
    flags = rec["sorted_flags"] if _str_list(rec.get("sorted_flags")) else list(MOE_TOPK_SORTED_FLAGS)
    for name in mods:
        r = sys.modules.get(name)
        if r is None:
            continue
        if getattr(r, "_mk_sorted_topk", False) is True:
            return "sorted", None
        for f in flags:
            try:
                if bool(_attr_or_none(r, f)):
                    return "sorted", None
            except Exception:  # noqa: BLE001 -- unreadable: not sorted
                pass
    return "refused", ("moe_topk_order: the kernel was checked against a native MoE top-k sorted by expert "
                       "(MK_SORTED_MOE_TOPK=1); this server's router does not sort it and the adapter does not "
                       f"declare {TOPK_DECLARATION} = True (its output independent of the native top-k order)")


def module_of(path):
    """The module path of a weight path (``a.b.w`` -> ``a.b``; ``mod|attr.chain`` -> ``mod``; ``w`` -> ``""``)."""
    path = str(path)
    if "|" in path:
        return path.split("|", 1)[0]
    return path.rsplit(".", 1)[0] if "." in path else ""


def check_backends(owner, specs, probes=None):
    """Problems of the live backends against ``mk_guard.json`` ``backends`` (``{module path: facts}``, the facts the
    kernel was built and gated on), probed with the spec's ``backends_probes`` (``probes``; None = the first set,
    BACKEND_PROBES_V1): every module's ``backend_facts`` must equal its record (a key missing on either side is a
    difference)."""
    probes = probes or BACKEND_PROBES_V1
    p = []
    for path, want in sorted((specs or {}).items()):
        if path:
            m, miss = resolve_path(owner, path)
            if miss:
                p.append(miss)
                continue
        else:
            m = owner
        got = backend_facts(m, probes)
        want = want if isinstance(want, dict) else {}
        for k in sorted(set(got) | set(want)):
            if got.get(k) != want.get(k):
                p.append(f"{path or '<layer>'}: {k} {got.get(k)!r}, built for {want.get(k)!r}")
    return p


# ---------------------------------------------------------------------------
# engagement line (U3.2)
# ---------------------------------------------------------------------------

def _cap(x):
    x = str(x)
    return x if len(x) <= FIELD_CAP else x[:FIELD_CAP - 3] + "..."


def engagement(decision):
    """The engagement line's object (ENGAGE_KEYS order) of an ``admit`` decision."""
    st = decision.get("stamp") or {}
    fw = decision.get("framework")
    checks = {"framework": "; ".join(decision.get("framework_problems") or []) or None,
              "spec": "; ".join(decision.get("spec_problems") or []) or None,
              "layout": "; ".join(decision.get("layout_problems") or []) or None,
              "weights": "; ".join(decision.get("weights_problems") or []) or None,
              "backend": "; ".join(decision.get("backend_problems") or []) or None,
              "init": decision.get("init_error"),
              "peer": decision.get("peer_error")}
    cat = next((k for k in CHECK_ORDER if checks[k]), None)
    ok = bool(decision.get("admitted"))
    wstat = decision.get("weights_status") or "undeclared"
    out = {"event": "engaged" if ok else "refused", "rank": decision.get("rank"), "pid": os.getpid(),
           "framework": st.get("name"), "installed": decision.get("installed"),
           "stamp": st.get("version") or st.get("commit"),
           "framework_check": {"no_stamp": "unknown"}.get(fw, fw),
           "spec": _cap(checks["spec"]) if checks["spec"] else "ok",
           "layout": _cap(checks["layout"]) if checks["layout"] else "ok",
           "weights": _cap(checks["weights"]) if checks["weights"] else wstat,
           "init": _cap(checks["init"]) if checks["init"] else decision.get("init") or "none",
           "category": None if ok else (cat or "unknown"),
           "reason": None if ok else _cap(f"{cat}: {checks[cat]}" if cat else "refused"),
           "fallback": "none" if ok else "native", "owner": decision.get("owner"), "ks": decision.get("ks"),
           "global_rank": decision.get("global_rank"), "world": decision.get("world"),
           "peer": _cap(checks["peer"]) if checks["peer"] else decision.get("peer") or "none"}
    # backend: "undeclared" (a spec without backends / moe_topk_order: an AITER or other MoE / linear backend with
    # the same weight shapes is NOT refused -- visible on every line, like weights), "ok" or the problem
    out["backend"] = _cap(checks["backend"]) if checks["backend"] else decision.get("backend") or "undeclared"
    eng = {k: out[k] for k in ENGAGE_KEYS}
    if "desc" in decision:      # W1: desc kernels only, trailing ("ok <key_tag>" or the problem)
        eng["desc"] = _cap(decision["desc"])
    return eng


def engagement_line(eng):
    return ENGAGE_TAG + json.dumps(eng, sort_keys=False, default=str)


def _emit(eng):
    _log(("engage", eng.get("ks"), eng["event"]), engagement_line(eng))


def parse_engagement(text, world=None):
    """Read the engagement lines out of a log (any prefix before ``[mk_guard] {``). Returns ``{verdict, kind, lines,
    ranks, categories, reasons, missing_ranks}``: verdict ``engaged`` (only engaged lines), ``refused`` (any refused
    line), ``no_line`` (none: the adapter never ran the guard); kind = ``engaged`` | ``refused_<category>`` (the
    first refused line's) | ``no_line``; with ``world`` (TP size) ranks without a line are listed and an all-engaged
    log missing a rank is verdict ``partial``. ``ranks`` maps rank (or ``pid<p>``) -> engaged / refused."""
    lines = []
    dec = json.JSONDecoder()
    for raw in str(text or "").splitlines():
        i = raw.find(ENGAGE_TAG + "{")
        if i < 0:
            continue
        try:
            d, _ = dec.raw_decode(raw[i + len(ENGAGE_TAG):])
        except ValueError:
            continue
        if isinstance(d, dict) and d.get("event") in ("engaged", "refused"):
            lines.append(d)
    ranks = {}
    for d in lines:
        key = d.get("rank") if d.get("rank") is not None else f"pid{d.get('pid')}"
        ranks[key] = "refused" if d["event"] == "refused" or ranks.get(key) == "refused" else "engaged"
    refused = [d for d in lines if d["event"] == "refused"]
    missing = [r for r in range(int(world)) if r not in ranks] if world else []
    if not lines:
        verdict, kind = "no_line", "no_line"
    elif refused:
        verdict, kind = "refused", f"refused_{refused[0].get('category') or 'unknown'}"
    else:
        verdict, kind = ("partial" if missing else "engaged"), "engaged"
    return {"verdict": verdict, "kind": kind, "lines": lines, "ranks": ranks,
            "categories": sorted({str(d.get("category")) for d in refused}),
            "reasons": list(dict.fromkeys(str(d.get("reason")) for d in refused)), "missing_ranks": missing}


# ---------------------------------------------------------------------------
# desc kernels (W1, mk.desc/1): mk_guard.json ``desc``; absent = everything above, unchanged
# ---------------------------------------------------------------------------

DESC_NUMERICS = {"ar_round": ("ar", "round"), "ar_order": ("ar", "order")}   # mk_guard.json numerics -> shim NATIVE


def _desc_mod():
    """``mk_runtime.desc`` next to this file (the package's when guard is ``mk_runtime.guard``, else loaded by path:
    fuse_gate loads the shared guard standalone)."""
    if __package__:
        return importlib.import_module(".desc", __package__)
    mod = sys.modules.get("_mk_desc_shared")
    if mod is None:
        spec = importlib.util.spec_from_file_location("_mk_desc_shared",
                                                      os.path.join(os.path.dirname(os.path.abspath(__file__)), "desc.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_mk_desc_shared"] = mod
        spec.loader.exec_module(mod)
    return mod


def _load_shim(ks, rel):
    """``(module, problem)``: the vendored desc shim ``<ks>/<rel>`` loaded by path under a private module name
    (``desc.load_shim``: one module per file, shared with the adapter's; a shim imports framework classes lazily,
    inside its functions; loading it never imports the framework)."""
    if not rel:
        return None, f"desc shim file {rel!r} is not a file inside kernel_src"
    return _desc_mod().load_shim(ks, rel)


def _shim_versions(mod):
    v = getattr(mod, "VERSIONS", None)
    v = v.get("versions") if isinstance(v, dict) else v
    return [x for x in v if isinstance(x, str)] if isinstance(v, (list, tuple)) else None


def _desc_spec(ks, guard):
    """mk_guard.json ``desc`` ``{abi, spec, shim: {framework, family, file}}`` -> ``{abi, file, spec, shim, module,
    numerics, problems}`` (spec problems: never skippable). The shim must declare the framework / family the doc
    names, ``VERSIONS`` (the installed version strings it was tested and gated on) and ``NATIVE``; mk_desc.json's
    shim must be the same; ``numerics`` keys must be ones the guard can compare (``DESC_NUMERICS``)."""
    D = _desc_mod()
    raw = guard.get("desc")
    out = {"abi": None, "file": None, "spec": None, "shim": {}, "module": None, "numerics": None, "problems": []}
    p = out["problems"]
    if not isinstance(raw, dict):
        p.append(f"{GUARD_FILE} desc is not {{abi, spec, shim}}")
        return out
    out["abi"], out["file"] = raw.get("abi"), raw.get("spec") or D.SPEC_FILE
    if raw.get("abi") != D.ABI:
        p.append(f"{GUARD_FILE} desc.abi {raw.get('abi')!r} != this runtime's {D.ABI}")
    dspec, dp = D.load_spec(ks, out["file"])
    out["spec"] = dspec
    p += [f"desc: {x}" for x in dp]
    shim = raw.get("shim") if isinstance(raw.get("shim"), dict) else {}
    out["shim"] = {k: shim.get(k) for k in ("framework", "family", "file")}
    if not (shim.get("framework") and shim.get("family") and shim.get("file")):
        p.append(f"{GUARD_FILE} desc.shim is not {{framework, family, file}}")
    elif isinstance(dspec, dict) and isinstance(dspec.get("shim"), dict) and any(
            dspec["shim"].get(k) != shim.get(k) for k in ("framework", "family")):
        p.append(f"{out['file']} shim {dspec['shim']} != {GUARD_FILE} desc.shim {out['shim']}")
    fw = (guard.get("framework") or {}).get("name")
    if shim.get("framework") and fw and fw != shim["framework"]:
        p.append(f"{GUARD_FILE} desc.shim.framework {shim['framework']!r} != framework.name {fw!r}")
    if shim.get("file"):
        mod, err = _load_shim(ks, shim["file"])
        if err:
            p.append(err)
        else:
            out["module"] = mod
            for k in ("framework", "family"):
                if getattr(mod, k.upper(), None) != shim.get(k):
                    p.append(f"desc shim {shim['file']} {k.upper()} {getattr(mod, k.upper(), None)!r} != "
                             f"{GUARD_FILE} desc.shim.{k} {shim.get(k)!r}")
            if not callable(getattr(mod, "matches", None)) and _shim_versions(mod) is None:
                p.append(f"desc shim {shim['file']} declares neither matches() nor a VERSIONS list")
            if not isinstance(getattr(mod, "NATIVE", None), dict):
                p.append(f"desc shim {shim['file']} declares no NATIVE dict")
    num = guard.get("numerics")
    if num is not None:
        if not isinstance(num, dict):
            p.append(f"{GUARD_FILE} numerics is not {{{', '.join(DESC_NUMERICS)}}}")
        else:
            out["numerics"] = num
            p += [f"{GUARD_FILE} numerics.{k}: no shim NATIVE declaration to compare it with ({sorted(DESC_NUMERICS)})"
                  for k in sorted(set(num) - set(DESC_NUMERICS))]
    nat = getattr(out["module"], "NATIVE", None) if out["module"] is not None else None
    nround = (nat.get("ar") or {}).get("round") if isinstance(nat, dict) and isinstance(nat.get("ar"), dict) else None
    tpw = ((dspec or {}).get("supports") or {}).get("tp_world") if isinstance(dspec, dict) else None
    if nround is not None and "ar_round" not in (out["numerics"] or {}) and tpw != [1]:
        p.append(f"{GUARD_FILE} numerics.ar_round missing: the shim declares NATIVE.ar.round {nround!r} and the build "
                 f"may all-reduce (supports.tp_world {tpw}); without the build's rounding the comparison would be "
                 f"skipped")
    return out


def _desc_support_problems(entries, ds):
    """A handback's support.json ``framework`` list (W1) against the loaded desc shim: one entry per shim, its
    ``name`` / ``shim`` the mk_guard.json desc.shim framework / file and its ``versions`` the shim's."""
    shim, mod = ds.get("shim") or {}, ds.get("module")
    want = {"name": shim.get("framework"), "shim": shim.get("file"),
            "versions": _shim_versions(mod) if mod is not None else None}
    for e in entries:
        have = {k: (e.get(k) if isinstance(e, dict) else None) for k in want}
        if have != want:
            return [f"support.json framework entry {have} != the vendored desc shim's {want}"]
    return [] if entries else ["support.json framework is an empty list"]


def _desc_framework(spec):
    """check_framework for a desc kernel: the installed framework is one the vendored shim covers --
    ``shim.matches(<installed version string>)`` when the shim defines it, else the version is in its ``VERSIONS``
    list -- instead of equal to the build stamp. Same result shape / statuses as ``check_framework``."""
    ds = spec["desc"]
    st = spec.get("framework") if isinstance(spec.get("framework"), dict) else {}
    out = {"installed": None, "stamp": {k: st.get(k) for k in STAMP_KEYS}}
    mod, shim = ds.get("module"), ds.get("shim") or {}
    name = shim.get("framework") or st.get("name")
    if mod is None or not name:
        return dict(out, status="unknown", problems=[f"desc shim {shim.get('file')!r} not loaded: the installed "
                                                     f"framework cannot be matched (see spec)"])
    inst = installed_framework(name, st.get("version_attrs"))
    out["installed"] = inst
    where = f"desc shim {shim.get('family')} ({shim.get('file')})"
    if not inst.get("version"):
        return dict(out, status="unknown", problems=[f"installed {name} version unknown; {where} covers "
                                                     f"{_shim_versions(mod)}"])
    try:
        f = getattr(mod, "matches", None)
        ok = bool(f(inst["version"])) if callable(f) else inst["version"] in (_shim_versions(mod) or [])
    except Exception as e:  # noqa: BLE001 -- a shim that cannot answer: no match
        return dict(out, status="mismatch", problems=[f"{where} matches() raised {type(e).__name__}: {e}"])
    if ok:
        return dict(out, status="match", problems=[])
    return dict(out, status="mismatch", problems=[f"installed {name} {inst['version']} is not covered by {where}: "
                                                  f"VERSIONS {_shim_versions(mod)}"])


def _desc_numerics(v, spec):
    """mk_guard.json ``numerics`` (the build's op_params, e.g. ``{"ar_round": "trunc"}``) against the shim's
    ``NATIVE`` declaration; a disagreement (or no declaration) adds framework problems (status mismatch). Not
    skippable: ALLOW_ENV skips the version comparison only."""
    ds = spec["desc"]
    num, mod = ds.get("numerics") or {}, ds.get("module")
    nat = getattr(mod, "NATIVE", None) if mod is not None else None
    probs = []
    for k in sorted(num):
        if k not in DESC_NUMERICS or not isinstance(nat, dict):
            continue        # a spec problem already
        a, b = DESC_NUMERICS[k]
        have = (nat.get(a) or {}).get(b) if isinstance(nat.get(a), dict) else None
        if have is None:
            probs.append(f"numerics: built with {k} {num[k]!r}, desc shim {(ds.get('shim') or {}).get('family')} "
                         f"declares no NATIVE.{a}.{b}")
        elif have != num[k]:
            probs.append(f"numerics: built with {k} {num[k]!r}, the installed framework's native {a}.{b} is "
                         f"{have!r} (desc shim {(ds.get('shim') or {}).get('family')} NATIVE)")
    v["numerics"] = "ok" if not probs else "mismatch"
    if probs:
        v["numerics_problems"] = probs
        v["problems"] = list(v["problems"]) + probs
        v["status"] = "mismatch"


def _desc_layout(spec, desc):
    """``(problems, engagement desc field)`` of the adapter's descriptor: ``desc.validate`` against mk_desc.json, each
    problem prefixed ``desc:``; the field is ``ok <key_tag>`` or the problems."""
    ds = spec.get("desc")
    if ds is None:
        return [f"desc: the adapter passed a descriptor but {GUARD_FILE} has no desc key"], None
    if desc is None:
        q = f"desc: no descriptor passed (admit(..., desc=...)); {GUARD_FILE} desc names {ds.get('file')}"
        return [q], q
    if ds.get("spec") is None:
        q = "desc: not validated (no usable mk_desc.json, see spec)"
        return [q], q
    D = _desc_mod()
    try:
        d = desc() if callable(desc) else desc
        probs = D.validate(d, ds["spec"])
        tag = None if probs else D.key_tag(d)
    except Exception as e:  # noqa: BLE001 -- a shim that cannot describe the layer: refuse, loudly
        probs = [f"the descriptor could not be built ({type(e).__name__}: {e})"]
    if probs:
        q = [f"desc: {x}" for x in probs]
        return q, "; ".join(q)
    return [], f"ok {tag}"


def _desc_unbuilt(ks, stat):
    """A desc kernel's admitted layout (engagement ``ok <key_tag>``) must have been BUILT through ``desc.variant``
    for this kernel_src: ``(abspath ks, key_tag)`` in ``desc.variants()`` once ``init`` ran (or, without ``init``,
    at the checks). ``mk_guard.json`` frees the build-param dims (``null``): only a variant built for the live
    descriptor makes that safe -- a kernel module imported directly keeps the Contract's constants (e.g. the
    ``req_to_token`` row stride) and would index the live tensors with them. None = built (or not applicable)."""
    if not (isinstance(stat, str) and stat.startswith("ok ")):
        return None
    tag = stat.split()[1]
    if (os.path.abspath(ks), tag) in _desc_mod().variants():
        return None
    return (f"desc: layout {tag} was not built through desc.variant for this kernel_src (the build-param dims are "
            f"free in {GUARD_FILE}: the adapter must build -- in init= -- and launch the module desc.variant returns)")


# ---------------------------------------------------------------------------
# decisions
# ---------------------------------------------------------------------------

def _framework_verdict(ks, spec):
    """The per-process framework verdict of ``ks`` (cached): check_framework + the ALLOW_ENV skip."""
    v = _STATE["framework"].get(ks)
    if v is not None:
        return v
    r = _desc_framework(spec) if spec.get("desc") is not None else check_framework(spec.get("framework"))
    v = {"status": r["status"], "problems": r["problems"], "installed": r.get("installed"),
         "stamp": r.get("stamp")}
    if r["status"] != "match" and _flag(ALLOW_ENV):
        v.update(status="skipped", would_be=r["status"], skipped_problems=r["problems"], problems=[])
        inst = (r.get("installed") or {}).get("version")
        st = r.get("stamp") or {}
        _log(("skip", ks), f"[mk_guard] framework check SKIPPED ({ALLOW_ENV}=1): installed {st.get('name')} {inst}, "
                           f"built for {st.get('version') or st.get('commit')} - gate re-validation only ({ks})")
    if spec.get("desc") is not None:
        _desc_numerics(v, spec)     # W1: never skipped by ALLOW_ENV
    _STATE["framework"][ks] = v
    return v


def _report():
    d = os.environ.get(REPORT_ENV)
    if not d:
        return
    try:
        os.makedirs(d, exist_ok=True)
        r = _rank()
        path = os.path.join(d, f"guard.rank{'x' if r is None else r}.pid{os.getpid()}.json")
        with open(path + ".tmp", "w") as fh:
            json.dump(dict(status(), rank=r, pid=os.getpid()), fh, indent=1, default=str)
        os.replace(path + ".tmp", path)
    except OSError as e:
        _log(("report", d), f"[mk_guard] cannot write {REPORT_ENV} {d}: {e}")


def _refuse(kind, ks, problems, key):
    line = f"[mk_guard] REFUSED {kind} rank {_rank()}: {'; '.join(problems)} -> native (super().forward) [{ks}]"
    _log(key, line)
    if _flag(STRICT_ENV):
        raise GuardRefusal(line)


def prepare(ks, ctx=None):
    """handback init.py ``prepare(ctx)``: the framework and spec checks, early (once per TP worker, before the KV
    cache exists); caches the process verdict ``admit`` reuses. Logs a refusal; raises only with MK_GUARD_STRICT=1."""
    ks = os.path.abspath(ks)
    spec = load_spec(ks)
    fw = _framework_verdict(ks, spec)
    out = {"ks": ks, "framework": fw["status"], "spec_problems": list(spec["problems"]),
           "problems": fw["problems"] + spec["problems"]}
    _STATE["decisions"].append(dict(out, phase="prepare", rank=_rank(), time=time.time()))
    _report()
    if fw["problems"]:
        _refuse("framework", ks, fw["problems"], ("framework", ks))
    if spec["problems"]:
        _refuse("spec", ks, spec["problems"], ("spec", ks))
    return out


def _owner_cache(owner):
    try:
        return owner.__dict__
    except AttributeError:
        return _STATE["owners"].setdefault(id(owner), {})


def _capturing():
    """True under CUDA graph capture (torch already imported by the adapter; never imported here)."""
    torch = sys.modules.get("torch")
    try:
        return bool(torch is not None and torch.cuda.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 -- no CUDA / no torch: not capturing
        return False


_GUARD_KEYS = ("_mk_guard", "_mk_guard_first", "_mk_guard_desc")    # the guard's own per-instance entries (never discarded)


def _attr_snapshot(owner, dicts=False):
    """The attribute dicts of ``owner`` (its ``__dict__`` and, for a torch module, ``_modules`` / ``_parameters`` /
    ``_buffers``) with a shallow copy of their entries, before an init. ``dicts`` (relayout only): also every other
    dict-valued attribute (``(dict, copy, name)``) -- a build that adds its state IN PLACE (``self._mk_states[key] =
    ...``, the retrofitted MiMo adapter) is undone too, so ``_held`` no longer reaches its PeerGroup via the layer."""
    out = []
    d = getattr(owner, "__dict__", None)
    if isinstance(d, dict):
        out.append((d, dict(d)))
        for k in ("_modules", "_parameters", "_buffers"):
            if isinstance(d.get(k), dict):
                out.append((d[k], dict(d[k])))
        if dicts:
            skip = {id(d)} | {id(x[0]) for x in out}
            for k, v in list(d.items()):
                if isinstance(k, str) and k not in _GUARD_KEYS and isinstance(v, dict) and id(v) not in skip:
                    skip.add(id(v))
                    out.append((v, dict(v), k))
    return out


def _discard(snapshot):
    """Undo what an init did to the layer's attributes: remove every entry it added, put back every entry it replaced
    or deleted (the half-initialised state is never kept). Returns the names touched. A tensor the init changed IN
    PLACE cannot be undone here: an init must not write the framework's tensors (roles/fusion_engineer.md)."""
    touched = []
    for d, old, *attr in snapshot:   # attr: the name of a dict-valued attribute (relayout's ``dicts`` snapshot)
        name = (lambda k: f"{attr[0]}[{k!r}]") if attr else (lambda k: k)
        for k in [k for k in d if k not in old and (attr or k not in _GUARD_KEYS)]:
            touched.append(name(k))
            d.pop(k, None)
        for k, v in old.items():
            if not attr and k in _GUARD_KEYS:
                continue
            if k not in d or d[k] is not v:
                touched.append(name(k))
                d[k] = v
    return touched


def _one_line(e):
    s = f"{type(e).__name__}: {e}".strip().replace("\n", " | ")
    return _cap(s)


def _group_of(group):
    """``(group, tp_rank, world, problem)`` of the adapter's ``group=`` (a torch.distributed CPU ProcessGroup -- the
    TP group's gloo ``cpu_group`` -- or a callable returning one; anything with ``rank()`` / ``size()``)."""
    if group is None:
        return None, None, None, None
    try:
        g = group() if callable(group) and not hasattr(group, "size") else group
        if g is None:
            return None, None, None, None
        return g, int(g.rank()), int(g.size()), None
    except Exception as e:  # noqa: BLE001 -- the same on every rank: a local refusal, no collective
        # W5, the one assumption left: no group = no agreement possible, so this refusal is local. It must happen on
        # every rank alike (the same framework call fails the same way everywhere); a rank-divergent failure here
        # leaves the other ranks waiting in the first agreement (the module doc, "assumption left").
        return None, None, None, f"the TP group could not be read ({_one_line(e)})"


def _all_min(group, value):
    """MIN of an int over ``group``: ``group.mk_all_min(v)`` when the group provides it (a framework shim / tests),
    else ``torch.distributed.all_reduce(MIN)`` of a CPU tensor on it (gloo)."""
    f = getattr(group, "mk_all_min", None)
    if callable(f):
        return int(f(int(value)))
    torch = sys.modules["torch"]
    t = torch.tensor([int(value)], dtype=torch.int64)
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN, group=group)
    return int(t.item())


def _agree(group, world, ok, what):
    """Every TP rank's verdict: ``(ok_everywhere, peer_problem)``. ``ok`` stays local without a group (world 1)."""
    if group is None or not world or world <= 1:
        return ok, None
    try:
        allv = bool(_all_min(group, 1 if ok else 0))
    except Exception as e:  # noqa: BLE001 -- the agreement itself failed: refuse (never run the kernel half-agreed)
        return False, f"the TP agreement on {what} failed ({_one_line(e)})"
    if ok and not allv:
        return False, f"another TP rank refused at {what}; every rank runs native"
    return allv, None


AGREE_FAILED = "the TP agreement on"     # peer_error prefix: the all-reduce itself raised (the group is broken)


# ---------------------------------------------------------------------------
# W5: collectives during init (interposition), IPC handles of a refused init, weights read at gate time
# ---------------------------------------------------------------------------

class _PeerAbort(Exception):
    """Raised by an interposed collective when another TP rank's init already failed (never reaches the adapter's
    caller: admit turns it into a peer refusal)."""


_TLS = threading.local()                      # .stack: the interposition contexts of this thread's admits
_IP = {"lock": threading.Lock(), "depth": 0, "mod": None, "orig": {}, "wrap": {}}
_SIGS = {}


def _group_arg(fn, args, kw):
    """``(known, group)`` of a torch.distributed collective call: the ``group`` keyword, else the positional
    argument bound to the ``group`` parameter, else that parameter's default (None = WORLD)."""
    if "group" in kw:
        return True, kw["group"]
    try:
        sig = _SIGS.get(fn)
        if sig is None:
            sig = _SIGS[fn] = inspect.signature(fn)
        b = sig.bind_partial(*args, **kw)
    except (TypeError, ValueError):
        return False, None
    if "group" in b.arguments:
        return True, b.arguments["group"]
    p = sig.parameters.get("group")
    if p is None:
        return False, None
    return True, (None if p.default is inspect.Parameter.empty else p.default)


def _world_call(fn, args, kw):
    """True when this ``new_group`` call is a WORLD collective: ``use_local_synchronization`` (keyword or bound
    positional) is absent or false -- with it true only the members call it, and a pre-check on the TP group would
    not pair."""
    if "use_local_synchronization" in kw:
        return not kw["use_local_synchronization"]
    try:
        sig = _SIGS.get(fn)
        if sig is None:
            sig = _SIGS[fn] = inspect.signature(fn)
        b = sig.bind_partial(*args, **kw)
    except (TypeError, ValueError):
        return False
    return not b.arguments.get("use_local_synchronization", False)


def _spans_world(ctx):
    """The guard's group is every process (WORLD itself, or a group of WORLD's size): a WORLD collective during init
    then pairs with the TP pre-check / agreement exactly like one on ``g``."""
    g, dist = ctx["g"], ctx["dist"]
    try:
        if getattr(getattr(dist, "group", None), "WORLD", object()) is g:
            return True
        return int(g.size()) == int(dist.get_world_size())
    except Exception:  # noqa: BLE001 -- unknown: not interposed (the pre-W5 behaviour)
        return False


def _same_group(ctx, grp):
    if grp is ctx["g"]:
        return True
    if grp is None:
        try:
            return getattr(getattr(ctx["dist"], "group", None), "WORLD", object()) is ctx["g"]
        except Exception:  # noqa: BLE001 -- no WORLD: not the guard's group
            return False
    return False


def _interposer(name, orig):
    def wrapped(*args, **kw):
        st = getattr(_TLS, "stack", None)
        ctx = st[-1] if st else None
        if ctx is None or ctx["inside"]:
            return orig(*args, **kw)
        if name in WORLD_COLLECTIVES:
            if not (_spans_world(ctx) and _world_call(orig, args, kw)):
                return orig(*args, **kw)
        else:
            known, grp = _group_arg(orig, args, kw)
            if not known or not _same_group(ctx, grp):
                return orig(*args, **kw)
        if ctx["aborted"]:
            raise _PeerAbort(ctx["aborted"])
        ctx["inside"] = True
        try:
            v = _all_min(ctx["g"], 1)
        except Exception as e:  # noqa: BLE001 -- the pre-check failed: abort (never enter the collective half-agreed)
            ctx["aborted"] = f"the TP pre-check before {name} at init failed ({_one_line(e)})"
            raise _PeerAbort(ctx["aborted"]) from e
        finally:
            ctx["inside"] = False
        if not v:
            ctx["aborted"] = (f"another TP rank refused at init (before this rank's {name}); every rank runs native")
            raise _PeerAbort(ctx["aborted"])
        ctx["count"] += 1
        ctx["inside"] = True
        try:
            return orig(*args, **kw)
        finally:
            ctx["inside"] = False
    wrapped.__wrapped__ = orig
    wrapped._mk_guard_interposer = name
    return wrapped


@contextlib.contextmanager
def _interposed(g, world):
    """While the block runs on this thread, every ``torch.distributed`` collective on ``g`` first agrees (``_all_min``
    1) that no rank failed; yields the context ``{count, aborted, ...}`` (None: not interposed -- no group, world 1
    or torch.distributed not loaded)."""
    dist = sys.modules.get("torch.distributed")
    if g is None or not world or world <= 1 or dist is None:
        yield None
        return
    with _IP["lock"]:
        if _IP["depth"] and _IP["mod"] is not dist:
            dist = None
        elif not _IP["depth"]:
            _IP.update(mod=dist, orig={}, wrap={})
            for n in COLLECTIVES + WORLD_COLLECTIVES:
                f = getattr(dist, n, None)
                if callable(f):
                    w = _interposer(n, f)
                    _IP["orig"][n], _IP["wrap"][n] = f, w
                    setattr(dist, n, w)
        if dist is not None:
            _IP["depth"] += 1
    if dist is None:
        yield None
        return
    ctx = {"g": g, "dist": dist, "inside": False, "aborted": None, "count": 0}
    stack = _TLS.__dict__.setdefault("stack", [])
    stack.append(ctx)
    try:
        yield ctx
    finally:
        stack.pop()
        with _IP["lock"]:
            _IP["depth"] -= 1
            if not _IP["depth"]:
                for n, f in _IP["orig"].items():
                    if getattr(_IP["mod"], n, None) is _IP["wrap"][n]:     # someone else's patch stays theirs
                        setattr(_IP["mod"], n, f)
                _IP.update(mod=None, orig={}, wrap={})


def _host():
    """The loaded ``mk_runtime.host`` (this package's ``host``; never imported here: it imports torch)."""
    for name in dict.fromkeys(([__package__ + ".host"] if __package__ else []) + ["mk_runtime.host"]):
        m = sys.modules.get(name)
        if m is not None and callable(getattr(m, "groups_since", None)):
            return m
    return None


def _host_mark():
    m = _host()
    try:
        return int(m.mark()) if m is not None else 0
    except Exception:  # noqa: BLE001 -- an older host: nothing to track
        return 0


def _host_groups(mark):
    """The PeerGroups this thread built since ``mark`` (empty without a loaded host)."""
    m = _host()
    try:
        return list(m.groups_since(mark)) if m is not None else []
    except Exception:  # noqa: BLE001
        return []


def _sync():
    """Device synchronize before unmapping peer memory (torch already loaded, not under capture)."""
    torch = sys.modules.get("torch")
    if torch is None or _capturing():
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:  # noqa: BLE001 -- no device: nothing in flight
        pass


RELEASE_NODES = 64      # the "still held?" walk: referrer nodes visited before a group counts as held (kept open)


def _registry_ids():
    m = _host()
    try:
        return set(m.registry_ids()) if m is not None and callable(getattr(m, "registry_ids", None)) else set()
    except Exception:  # noqa: BLE001
        return set()


def _held(pg, owner, ignore=()):
    """True when something outside the refused init still reaches ``pg`` (W5 review): a walk UP the referrer graph
    (``gc.get_referrers``) from the group that reaches a module or its globals dict (a module-level cache:
    ``_PEER``, ``_STATE[(width,)]``), a class, or the layer itself (an attribute init did not add) -- or that visits
    more than ``RELEASE_NODES`` objects (unknown: kept) -- means held. Frames (the failed init's locals in a
    traceback, this walk's own) and the host registry / guard bookkeeping containers (``ignore``) hold nothing.
    A group only the discarded state or nothing at all reaches is free to close; a held group is left open (a
    shared group the next layer reuses must stay mapped -- at worst the pre-W5 leak). Any error: held."""
    try:
        import gc
        import types
        roots = {id(owner)}
        od = getattr(owner, "__dict__", None)
        if isinstance(od, dict):
            roots.add(id(od))
        for m in list(sys.modules.values()):
            if m is not None:
                roots.add(id(m))
                md = getattr(m, "__dict__", None)
                if isinstance(md, dict):
                    roots.add(id(md))
        todo, seen = [pg], {id(pg)}
        skip = set(ignore) | _registry_ids() | {id(todo), id(seen), id(roots)}
        while todo:
            refs = gc.get_referrers(todo.pop())
            skip.add(id(refs))
            for r in refs:
                i = id(r)
                if i in skip or i in seen or isinstance(r, types.FrameType):
                    continue
                if i in roots or isinstance(r, (type, types.ModuleType)):
                    return True
                seen.add(i)
                if len(seen) > RELEASE_NODES:
                    return True
                todo.append(r)
            del refs
        return False
    except Exception:  # noqa: BLE001 -- unknown: keep it open
        return True


def _release(groups, group=None, world=None, barrier=False, owner=None, ignore=()):
    """Close the PeerGroups a refused init built (W5): synchronize, optionally a ``_all_min`` barrier over the TP group
    (every rank agreed the refusal, so every rank reaches it), then ``close()`` each one nothing outside the refused
    init still holds (``_held``; ``ignore`` = ids of the caller's own lists holding them). Returns ``(closed,
    kept)``."""
    if not groups and not barrier:
        return 0, 0
    _sync()
    if barrier and group is not None and world and world > 1:
        try:
            _all_min(group, 1)
        except Exception:  # noqa: BLE001 -- close anyway
            pass
    n = kept = 0
    ign = set(ignore) | {id(groups)}
    for pg in groups:
        if _held(pg, owner, ign):
            kept += 1
            continue
        try:
            pg.close()
            n += 1
        except Exception:  # noqa: BLE001 -- best effort; the refusal stands
            pass
    return n, kept


def _tensorish(x):
    t = type(x)
    return not isinstance(x, type) and all(callable(getattr(t, k, None)) for k in ("data_ptr", "stride", "element_size")) \
        and hasattr(x, "shape")


def _span(t):
    """``(lo, hi)`` byte range a tensor addresses (None: empty or unreadable)."""
    try:
        lo, es = int(t.data_ptr()), int(t.element_size())
        shape, stride = [int(x) for x in t.shape], [int(x) for x in t.stride()]
    except Exception:  # noqa: BLE001
        return None
    if any(n <= 0 for n in shape) or not lo:
        return None
    return lo, lo + (sum((n - 1) * abs(s) for n, s in zip(shape, stride)) + 1) * es


_OPAQUE = (type(sys), type, type(len), type(lambda: 0))


def _owner_tensors(owner, specs, skip_ids):
    """``[(lo, hi, name, declared)]``: the declared paths, then the layer's parameters / buffers / plain tensor
    attributes (a walk of ``__dict__`` and ``_parameters`` / ``_buffers`` / ``_modules``), the init's own entries
    (``skip_ids``) excluded."""
    out, seen = [], {id(owner)} | set(skip_ids)
    for s in specs or []:
        t, miss = resolve_path(owner, s.get("path", ""))
        sp = _span(t) if not miss and _tensorish(t) else None
        if sp:
            out.append((sp[0], sp[1], s["path"], True))
    stack, nodes = [(owner, "", 0)], 0
    while stack and nodes < RECORD_NODES:
        obj, pre, depth = stack.pop()
        nodes += 1
        d = getattr(obj, "__dict__", None)
        if not isinstance(d, dict):
            continue
        items = []
        for k, v in list(d.items()):
            if k in ("_parameters", "_buffers", "_modules") and isinstance(v, dict):
                items += list(v.items())
            elif k not in _GUARD_KEYS:
                items.append((k, v))
        for k, v in items:
            if v is None or id(v) in seen or isinstance(v, _OPAQUE):
                continue
            seen.add(id(v))
            if _tensorish(v):
                sp = _span(v)
                if sp:
                    out.append((sp[0], sp[1], f"{pre}{k}", False))
            elif depth < RECORD_DEPTH and isinstance(getattr(v, "__dict__", None), dict):
                stack.append((v, f"{pre}{k}.", depth + 1))
    return out


def _added_pointers(owner, snap):
    """Data pointers of every tensor reachable from what init added to / replaced on the layer, plus the optional
    ``owner.mk_guard_pointers()`` (a device pointer table; not under capture). Returns (pointers, roots' ids)."""
    roots = []
    for d, old in snap or []:
        for k, v in list(d.items()):
            if k not in _GUARD_KEYS and (k not in old or old[k] is not v):
                roots.append(v)
    ptrs, seen, nodes = [], set(), 0
    stack = [(v, 0) for v in roots]
    while stack and nodes < RECORD_NODES:
        x, depth = stack.pop()
        if x is None or id(x) in seen or isinstance(x, (_OPAQUE, str, bytes, int, float, bool)):
            continue
        seen.add(id(x))
        nodes += 1
        if _tensorish(x):
            try:
                ptrs.append(int(x.data_ptr()))
            except Exception:  # noqa: BLE001
                pass
            continue
        if depth >= RECORD_DEPTH:
            continue
        if isinstance(x, dict):
            stack += [(v, depth + 1) for v in list(x.values())]
        elif isinstance(x, (list, tuple, set, frozenset)):
            stack += [(v, depth + 1) for v in list(x)]
        elif isinstance(getattr(x, "__dict__", None), dict):
            stack += [(v, depth + 1) for v in list(x.__dict__.values())]
    hook = getattr(owner, POINTERS_HOOK, None)
    if callable(hook) and not _capturing():
        try:
            ptrs += [int(p) for p in hook() or []]
        except Exception:  # noqa: BLE001 -- record only
            pass
    return ptrs, {id(v) for v in roots}


def record_reads(owner, snap, specs):
    """W5 (MK_GUARD_RECORD_READS=1): ``(weights_read, weights_read_undeclared)`` -- the layer tensors (declared path
    when one covers the pointer, else the smallest attribute tensor holding it) the state an init added points into."""
    ptrs, roots = _added_pointers(owner, snap)
    table = _owner_tensors(owner, specs, roots)
    declared = {str(s.get("path", "")).replace("|", ".") for s in specs or []}
    read = set()
    for p in ptrs:
        hit = [e for e in table if e[0] <= p < e[1]]
        if not hit:
            continue
        dec = [e for e in hit if e[3]]
        if dec:
            read |= {e[2] for e in dec}
        else:
            m = min(e[1] - e[0] for e in hit)
            read |= {e[2] for e in hit if e[1] - e[0] == m}
    read = sorted(read)
    return read, [r for r in read if r.replace("|", ".") not in declared]


_EXIT = (KeyboardInterrupt, SystemExit, GeneratorExit)


def _run_hook(fn, snap):
    """``fn()`` under the refusal rule: ``(value, error_text, exc, touched, reraise)``. Any BaseException undoes the
    attributes ``fn`` touched; an interpreter exit (or another non-Exception) is re-raised by the caller after the
    refusal is cached."""
    try:
        return fn(), None, None, [], None
    except BaseException as e:  # noqa: BLE001 -- ANY failure: refused + native, never a half-built kernel
        return None, _one_line(e), e, _discard(snap), (None if isinstance(e, Exception) else e)


def _run_interposed(fn, snap, g, world):
    """``_run_hook(fn, snap)`` with the collectives on ``g`` interposed (W5). Returns ``(error, exc, dropped, reraise,
    abort, prechecked)``: ``abort`` = the peer refusal an interposed pre-check learnt (agreed already: the caller
    skips its agreement), ``prechecked`` = None when nothing was interposed, else the number of pre-checks passed."""
    with _interposed(g, world) as ip:
        _, err, exc, dropped, reraise = _run_hook(fn, snap)
    abort = ip["aborted"] if ip else None
    if abort and err is None:        # the adapter swallowed the abort: still refused, its state still goes
        dropped = _discard(snap)
    return err, exc, dropped, reraise, abort, (ip["count"] if ip else None)


def spec_decode_problems(owner, sd):
    """D1: a kernel frozen for ``num_speculative_tokens`` k (mk_guard.json ``spec_decode``) runs only in a deployment
    with the same k: every submodule of ``owner`` with an integer ``num_spec`` (vLLM's linear-attention / GDN / KDA
    modules size their conv state and spec slots with it) must have k. None found: refused (the deployment's k is
    unknown). [] without ``sd`` (a kernel frozen on decode only: unchanged)."""
    if not sd:
        return []
    want = int(sd["num_speculative_tokens"])
    got = set()
    mods = owner.modules() if callable(getattr(owner, "modules", None)) else [owner]
    for m in mods:
        v = getattr(m, "num_spec", None)
        if isinstance(v, int) and not isinstance(v, bool):
            got.add(int(v))
    if not got:
        return [f"spec_decode: no submodule reports num_spec (the kernel was frozen for num_speculative_tokens {want})"]
    if got != {want}:
        return [f"spec_decode: the deployment's num_spec {sorted(got)} != {want} the kernel was frozen for"]
    return []


def admit(owner, ks, tensors, init=None, group=None, connect=None, desc=None):
    """The adapter's one line: True = run the monokernel; False = refused, run ``super().forward``. ``tensors`` is a
    callable (evaluated once, on the first call of this layer instance) or a dict ``{name: tensor}`` of exactly the
    KV caches / block tables whose pointers the kernel gets, keyed as in mk_guard.json ``tensors``. ``init`` (U5,
    optional) is the adapter's lazy state builder: run once, here, after every check passed; any exception refuses
    for good with the state it added discarded. ``group`` (optional) is the TP group (a CPU ProcessGroup, or a
    callable returning it): with it the decision is collective -- an all-reduce MIN after the checks and again after
    ``init`` -- so one rank refusing makes every rank native (the kernel's cross-rank all-reduce never waits for a
    native rank), and ``rank`` / ``per_rank`` are the TP rank; the collectives ``init`` runs on that group are
    interposed (W5, module doc). ``connect`` (W5, optional): the collective part of the state (the PeerGroup
    exchange), run after ``init`` (then local only) and one more agreement, followed by its own. The PeerGroups a
    refused init / connect built are closed. Under graph capture the first decision waits (False, not cached).
    ``desc`` (W1, a desc kernel: mk_guard.json ``desc``) is the shim's ``mk.desc/1`` descriptor (or a callable
    returning it): ``desc.validate`` against kernel_src/mk_desc.json joins the layout check (``desc: ...``); after
    ``init`` the admitted layout must have been built through ``desc.variant``."""
    cache = _owner_cache(owner)
    ks = os.path.abspath(ks)
    hit = cache.get("_mk_guard")
    if hit is not None and hit[0] == ks:
        return hit[1]
    if (init is not None or connect is not None) and _capturing():
        return False            # the lazy state is built on an eager call: decide there
    spec = load_spec(ks)
    fw = _framework_verdict(ks, spec)
    g, tp_rank, world, group_problem = _group_of(group)
    grank = _rank()
    rank = tp_rank if g is not None else grank
    refusal, variant = None, None
    try:
        ts = tensors() if callable(tensors) else tensors
        layout, variant = variant_problems(owner, ts, spec)
    except GuardRefusal as e:   # W5: refused, agreed with the peers, re-raised after the refusal is cached
        refusal, layout = e, [f"the adapter's tensors refused ({_one_line(e)})"]
    except Exception as e:  # noqa: BLE001 -- a renamed framework field: refuse, loudly
        layout = [f"the adapter's tensors could not be read ({type(e).__name__}: {e})"]
        if "out of bounds" in str(e) and any(isinstance(t, dict) and t.get("span") is not None
                                             for t in (spec.get("tensors") or {}).values()):
            # GLM-5.3 e2e: a [pages, 1, 1, page stride] view of a padded state page that starts past the storage
            # start runs past the storage end; the span view does not
            layout[-1] += (" -- a whole-page view of a padded state page? build [pages, 1, 1, span] with the page "
                           "stride (mk_runtime.guard.state_page_view)")
    dstat = None
    if desc is not None or spec.get("desc") is not None:
        dprob, dstat = _desc_layout(spec, desc)
        layout = layout + dprob
        unbuilt = (_desc_unbuilt(ks, dstat) if init is None and not (layout or fw["problems"] or spec["problems"])
                   else None)
        if unbuilt:             # W1: no init: the variant must exist at the checks
            layout, dstat = layout + [unbuilt], unbuilt
    if spec.get("weights") is None:
        weights, wstat = [], "undeclared"
    else:
        try:
            weights = check_weights(owner, spec["weights"], rank)
        except Exception as e:  # noqa: BLE001 -- refuse, loudly
            weights = [f"the weight paths could not be resolved ({type(e).__name__}: {e})"]
        wstat = "ok" if not weights else "refused"
    if spec.get("backends") is None:
        backend, bstat = [], "undeclared"
    else:
        try:
            backend = check_backends(owner, spec["backends"], spec.get("backends_probes"))
        except Exception as e:  # noqa: BLE001 -- refuse, loudly
            backend = [f"the backends could not be probed ({type(e).__name__}: {e})"]
        bstat = "ok" if not backend else "refused"
    topk_stat = None
    if spec.get("moe_topk_order") is not None:     # checked on sorted top-k: the server's must be, or declared
        try:
            topk_stat, tp = moe_topk_order(owner, spec.get("moe_topk_order"))
        except Exception as e:  # noqa: BLE001 -- refuse, loudly
            topk_stat, tp = "refused", f"moe_topk_order could not be probed ({type(e).__name__}: {e})"
        if tp:
            backend = backend + [tp]
            bstat = "refused"
        elif bstat == "undeclared":
            bstat = "ok"
    ok = not (fw["problems"] or spec["problems"] or layout or weights or backend or group_problem)
    ok, peer_error = _agree(g, world, ok, "the checks")
    peer_error = group_problem or peer_error
    init_status, init_error, init_exc, dropped, reraise = ("none" if init is None else "not_run"), None, None, [], None
    snap = _attr_snapshot(owner) if ok else None
    hooks = [(n, f) for n, f in (("init", init), ("connect", connect)) if f is not None]
    extra, hmark = {}, (_host_mark() if ok and hooks else None)
    if connect is not None:
        extra["connect"] = "not_run"
    for name, fn in hooks:
        if not ok:
            break
        err, exc, drop, rr, abort, pre = _run_interposed(fn, snap, g, world)
        if pre is not None:
            extra["prechecked"] = extra.get("prechecked", 0) + pre
        if name == "connect":
            extra["connect"] = "ok" if err is None and not abort else "refused"
        init_status = "ok" if err is None and not abort else "refused"
        if err is not None:
            init_error, init_exc, reraise = (err if name == "init" else f"connect: {err}"), exc, rr
            dropped = drop
        if abort:                   # agreed already: the failing rank's agreement paired with the pre-check
            init_error, init_exc, ok, peer_error = None, None, False, abort
            dropped = drop or dropped
            extra["aborted_by_peer"] = True
            break
        unbuilt = (_desc_unbuilt(ks, dstat) if name == "init" and err is None and spec.get("desc") is not None
                   else None)
        if unbuilt:             # W1: init ran but did not build the admitted layout's variant: refused (layout)
            layout, dstat = layout + [unbuilt], unbuilt
        ok, peer_error = _agree(g, world, err is None and not unbuilt, name)
        if err is None and not ok:
            dropped = _discard(snap)
    groups = _host_groups(hmark) if hmark is not None else []
    if hooks and not ok and groups:
        extra["groups_closed"], kept = _release(groups, owner=owner)
        if kept:
            extra["groups_kept"] = kept
        groups = []
    if ok and hooks and _flag(RECORD_ENV):
        try:
            extra["weights_read"], extra["weights_read_undeclared"] = record_reads(owner, snap, spec.get("weights"))
        except Exception as e:  # noqa: BLE001 -- record only
            extra["weights_read_error"] = _one_line(e)
    lid = getattr(owner, "layer_id", None)
    who = f"{type(owner).__name__}#{lid if lid is not None else id(owner)}"
    dec = {"phase": "admit", "ks": ks, "owner": who, "rank": rank, "global_rank": grank, "world": world,
           "admitted": ok, "framework": fw["status"], "framework_problems": fw["problems"],
           "spec_problems": list(spec["problems"]), "layout": "ok" if not layout else "refused",
           "layout_problems": layout, "weights": wstat, "weights_problems": weights, "backend": bstat,
           "backend_problems": backend, "init": init_status,
           "init_error": init_error, "init_discarded": dropped,
           "peer": "none" if g is None or not world or world <= 1 else ("ok" if peer_error is None else "refused"),
           "peer_error": peer_error, "time": time.time()}
    if spec.get("variants"):
        dec["variant"] = variant
    if topk_stat is not None:
        dec["moe_topk_order"] = topk_stat
    dec.update(extra)
    if spec.get("desc") is not None:
        dec["desc"] = dstat
    eng = engagement(dict(dec, stamp=spec.get("framework") or {}, weights_status=wstat,
                          installed=(fw.get("installed") or {}).get("version")))
    dec["engagement"] = eng
    _STATE["decisions"].append(dec)
    cache["_mk_guard"] = (ks, ok)
    if ok:
        cache["_mk_guard_first"] = {"ks": ks, "snap": snap, "group": g, "world": world, "dec": dec, "groups": groups}
        if spec.get("desc") is not None:     # W1: relayout() agrees a later layout over the same group
            cache["_mk_guard_desc"] = {"ks": ks, "group": g, "world": world, "dec": dec}
    _report()
    _emit(eng)
    if reraise is not None:
        raise reraise
    if refusal is not None:
        raise refusal
    if fw["problems"]:
        _refuse("framework", ks, fw["problems"], ("framework", ks))
    if spec["problems"]:
        _refuse("spec", ks, spec["problems"], ("spec", ks))
    if layout:
        _refuse("layout", ks, layout, ("layout", ks, id(owner)))
    if weights:
        _refuse("weights", ks, weights, ("weights", ks, id(owner)))
    if backend:
        _refuse("backend", ks, backend, ("backend", ks, id(owner)))
    if init_error:
        line = (f"[mk_guard] REFUSED init rank {rank}: {init_error} (state discarded: {dropped}) -> native "
                f"(super().forward) for good [{ks}]")
        _log(("init", ks, id(owner)), line)
        if _flag(STRICT_ENV):
            raise GuardRefusal(line) from init_exc
    elif peer_error:
        _refuse("peer", ks, [peer_error], ("peer", ks, id(owner)))
    return ok


def call(owner, ks, run, native):
    """The adapter's kernel-path call (U5): ``return guard.call(self, _KS, lambda: <kernel path>, lambda: <native>)``.
    The FIRST call after ``admit`` admitted runs under the init refusal rule -- the kernel's JIT compile / trace and
    its first launch happen here (FlyDSL compiles on the first call) -- and, with admit's ``group``, the outcome is
    agreed by every TP rank: any exception (on any rank) undoes what init added, closes the PeerGroups init (or this
    call) built -- after a device synchronize and, with a group, a barrier (W5) --, caches the refusal (later calls
    stay native, no retry), prints a ``refused`` engagement line (category ``init``, ``init`` = ``first call: ...``)
    and returns ``native()`` for this call. Every later call is one dict lookup + ``run()``. MK_GUARD_STRICT=1
    raises."""
    cache = _owner_cache(owner)
    first = cache.get("_mk_guard_first")
    if first is None:
        return run()
    hmark = _host_mark()
    out, err, exc, _, reraise = _run_hook(run, [])
    ok, peer_error = _agree(first["group"], first["world"], err is None, "the first kernel call")
    if ok:
        cache.pop("_mk_guard_first", None)
        return out
    dropped = _discard(first["snap"] or [])
    cache.pop("_mk_guard_first", None)
    fg = first.get("groups") or []
    groups = list(fg) + [x for x in _host_groups(hmark) if x not in fg]
    w = first["world"]
    closed, kept = _release(groups, first["group"], w,
                            barrier=bool(w and w > 1 and not str(peer_error or "").startswith(AGREE_FAILED)),
                            owner=owner, ignore={id(fg), id(first)})
    ksa = first["ks"]
    cache["_mk_guard"] = (ksa, False)
    prev = first["dec"]
    dec = dict(prev, phase=prev.get("phase", "admit"), admitted=False, init="refused", time=time.time(),
               init_error=("first call: " + err) if err else None, init_discarded=dropped,
               peer=("refused" if peer_error else prev.get("peer")), peer_error=peer_error, first_call=True)
    if closed:
        dec["groups_closed"] = closed
    if kept:
        dec["groups_kept"] = kept
    dec.pop("engagement", None)
    spec = load_spec(ksa)
    eng = engagement(dict(dec, stamp=spec.get("framework") or {}, weights_status=prev.get("weights"),
                          installed=(prev.get("engagement") or {}).get("installed")))
    dec["engagement"] = eng
    _STATE["decisions"].append(dec)
    _report()
    _emit(eng)
    if reraise is not None:
        raise reraise
    why = dec["init_error"] or peer_error
    line = (f"[mk_guard] REFUSED init rank {dec.get('rank')}: {why} (state discarded: {dropped}) -> native "
            f"(super().forward) for good [{ksa}]")
    _log(("first", ksa, id(owner)), line)
    if _flag(STRICT_ENV):
        raise GuardRefusal(line) from exc
    return native()


def relayout(owner, ks, desc, build, group=None):
    """W1, desc kernels only: a layout the adapter meets AFTER ``admit`` admitted this layer instance (a new
    descriptor fingerprint: a re-allocated pool, another width) -- ``return super().forward(...)`` unless
    ``guard.relayout(self, _KS, lambda: <descriptor>, lambda: <build the state for it through desc.variant>,
    group=<admit's group>)``. The same rules as admit's layout check + init, agreed by every TP rank: ``desc()``
    (the shim's describe) and ``desc.validate`` against mk_desc.json, then -- only when every rank's descriptor
    validated -- ``build()`` under the init refusal rule with its collectives on the group interposed (W5, exactly
    admit's init: a rank failing before its PeerGroup exchange never meets the others' all_gather_object) and the
    variant check (``_desc_unbuilt``). True = run the kernel on it; the new variant's first compile / launch then runs
    under ``call``'s first-call refusal rule (agreed). Any problem / exception on any rank refuses the instance FOR
    GOOD on every rank (what ``build`` added is discarded -- attributes, and entries added / replaced IN PLACE in a
    dict-valued attribute (``self._mk_states[key] = ...``) -- and the PeerGroups it built are closed -- ``_held``
    keeps a shared one --, later calls stay native via admit's cache, a ``refused`` engagement line, category ``layout`` --
    ``init`` for a build failure --, phase ``relayout``); never raises (MK_GUARD_STRICT=1 does). Every rank runs the
    same number of agreements on every path: one (``a new layout``) when a descriptor is refused, else two (the
    build's: its own agreement, or the interposed pre-check that paired with a failing rank's). Under graph capture:
    False, nothing cached (a new layout is never built while capturing: native for that capture). Not admitted / no
    desc kernel: False. ``group`` default: admit's (also when ``group`` cannot be read: the agreement must pair)."""
    cache = _owner_cache(owner)
    ks = os.path.abspath(ks)
    hit, info = cache.get("_mk_guard"), cache.get("_mk_guard_desc")
    if hit is None or hit[0] != ks or not hit[1] or not info or info.get("ks") != ks:
        return False
    if _capturing():
        return False
    spec = load_spec(ks)
    g, world, gp = info.get("group"), info.get("world"), None
    if group is not None:
        g2, _, w2, gp = _group_of(group)
        if not gp:
            g, world = g2, w2
    layout, dstat = _desc_layout(spec, desc)
    if gp:
        layout = layout + [gp]
    ok, peer_error = _agree(g, world, not layout, "a new layout")
    snap = _attr_snapshot(owner, dicts=True)
    build_error, exc, dropped, reraise, extra = None, None, [], None, {}
    hmark = _host_mark() if ok else None
    if ok:
        build_error, exc, dropped, reraise, abort, pre = _run_interposed(build, snap, g, world)
        if pre is not None:
            extra["prechecked"] = pre
        if abort:                   # agreed already: the failing rank's agreement paired with the pre-check
            build_error, exc, ok, peer_error = None, None, False, abort
            extra["aborted_by_peer"] = True
        else:
            unbuilt = _desc_unbuilt(ks, dstat) if build_error is None else None
            if unbuilt:
                layout, dstat = layout + [unbuilt], unbuilt
            ok, peer_error = _agree(g, world, build_error is None and not unbuilt, "the new layout's build")
            if build_error is None and not ok:
                dropped = _discard(snap)
    groups = _host_groups(hmark) if hmark is not None else []
    first = cache.get("_mk_guard_first")
    if ok:
        prev = info.get("dec") or {}
        if first is not None and first.get("ks") == ks:     # admit's first call still pending: one rule covers both
            fg = first.get("groups") or []     # + the build's in-place dict entries (undone after admit's snapshot)
            cache["_mk_guard_first"] = dict(first, groups=list(fg) + [x for x in groups if x not in fg],
                                            snap=list(first.get("snap") or []) + [x for x in snap if len(x) == 3])
        else:
            cache["_mk_guard_first"] = {"ks": ks, "snap": snap, "group": g, "world": world, "groups": groups,
                                        "dec": dict(prev, phase="relayout", desc=dstat)}
        return True
    cache.pop("_mk_guard_first", None)
    cache.pop("_mk_guard_desc", None)
    cache["_mk_guard"] = (ks, False)
    if first is not None and first.get("ks") == ks:     # no kernel ran on admit's groups yet: closed too (no barrier)
        fg = first.get("groups") or []
        groups = list(fg) + [x for x in groups if x not in fg]
        ign = {id(fg), id(first)}
    else:
        ign = set()
    if groups:
        extra["groups_closed"], kept = _release(groups, owner=owner, ignore=ign)
        if kept:
            extra["groups_kept"] = kept
    prev = info.get("dec") or {}
    dec = dict(prev, phase="relayout", admitted=False, time=time.time(), layout="refused" if layout else "ok",
               layout_problems=layout, init="refused" if build_error else prev.get("init"),
               init_error=("relayout build: " + build_error) if build_error else None, init_discarded=dropped,
               peer=("refused" if peer_error else prev.get("peer")), peer_error=peer_error, desc=dstat)
    dec.update(extra)
    dec.pop("engagement", None)
    eng = engagement(dict(dec, stamp=spec.get("framework") or {}, weights_status=prev.get("weights"),
                          installed=(prev.get("engagement") or {}).get("installed")))
    dec["engagement"] = eng
    _STATE["decisions"].append(dec)
    _report()
    _emit(eng)
    if reraise is not None:
        raise reraise
    why = "; ".join(layout) or dec["init_error"] or peer_error
    line = (f"[mk_guard] REFUSED relayout rank {prev.get('rank')}: {why} (state discarded: {dropped}) -> native "
            f"(super().forward) for good [{ks}]")
    _log(("relayout", ks, id(owner)), line)
    if _flag(STRICT_ENV):
        raise GuardRefusal(line) from exc
    return False
