#!/usr/bin/env python3
"""Mechanical checks of a layer kind's stage contract (PHASE=contract of layer_architect).

    contract_stage.py inspect   --task T                  what Freeze captured, for writing ref_stages.py
    contract_stage.py draft     --task T [--out DIR] [--check-refs]
                                                          recipes + backend table -> stages.json / ref_stages.py draft
    contract_stage.py check-refs --task T --contract C    every reference against the captured boundaries
    contract_stage.py calibrate --task T --contract C [--write [--rerun-controls]]
                                                          layer tol from derived / measured / noise
    contract_stage.py finish --task T --contract C --stage-root R
                                                          the workflow's verdict on the finished Contract
    contract_stage.py native-sources --contract C         C/native_sources.json well formed, files exist
    contract_stage.py fit-params --task T --contract C [--stages a,b] [--cap 64] [--dry-run] [--all] [--hints DIR]
                                                          template op_params fitted from the capture (V2,
                                                          contract_fit.py): C/fit_params.json, C/table_delta.json;
                                                          default only the template stages check-refs fails on
                                                          (U4), --all every one
    contract_stage.py identify --task T --contract C [--framework-src DIR]
                                                          W2: re-identify what the draft could not map
                                                          (C/table_unresolved.json) from the weight index and the
                                                          framework source (contract_identify.py): writes only
                                                          C/run_aliases.json + C/identify_report.json; draft again

``C`` (``EVAL_DIR/contracts/<kind>/``) holds ``stages.json`` and ``ref_stages.py``. The agent writes
those two; this script only runs them against what Freeze recorded, so the verdicts do not depend
on the agent reading its own numbers right.

``ref_stages.py`` exposes, next to its float64 stage functions:

    CHECKS = {"<check name>": {"stages": ["<stage id>", ...], "run": fn, "numerics": {...}}}
    LAYER = fn

``fn(S, i)`` gets a ``Session`` and a captured step index and returns ``(rank, output_name, ref,
captured)`` tuples: ``ref`` is the float64 reference computed from captured inputs, ``captured`` the
captured tensor it must reproduce, passed as the object ``S`` returned (``S.boundary(...)["out"]``,
``S.step(...)["out"][0]``, ...). A tensor not taken from the capture is refused, so a reference
cannot be checked against itself. A check that covers one stage takes that stage's numerics from
``stages.json`` (per output name, or the stage's own ``tol``/``max_abs``); a check over a chain of
stages (cut points Freeze did not capture are checked through the next captured boundary) gives its
own ``numerics``, composed with ``ref_stage_lib.compose``. Every stage must be covered by a check.
``LAYER`` is the whole layer composed from the stage references, against the captured layer output.

``check-refs`` writes ``C/ref_check.json`` and prints ``CONTRACT_REFS: PASS|FAIL``. ``calibrate``
measures ``LAYER`` on every captured step and rank (``measured``), reads ``BASELINE_NOISE``
(``meta.numerics.baseline_noise``, recorded by the Freeze smoke) and the derived envelope
(``stages.json`` ``numerics.layer_derived``), and sets

    layer_tol = min(derived, max(4 * measured, 4 * noise))

Every negative control must then still fail at least one check at ``3 * layer_tol``, judged by the
harness's own pass test (every candidate runs every check, so a bug only the multi-step sequence check
sees, e.g. one on the attention branch diluted by the residual in a single step, is still caught;
``caught_at_margin`` records which checks catch each control). The recorded ``min_failing_err`` cannot stand in for that: the harness reports
``max|o-r| / (|r| + tol*RMS(r))``, whose floor scales with the tol it was recorded at, while a case
fails when ``max|o-r| / (|r| + RMS(r)) > tol``. A case that fails at a tol fails at every lower one,
so when ``3 * layer_tol`` is at or below the tol Freeze recorded the controls at, Freeze already proved
the margin. Under ``meta.compare`` form decoder_residual or carried a case's error does not depend on the tol, so
when verify_freeze recorded every control's per-case errors the margin and the re-record at the new
tol are read off those records (``offline``), without the GPU. Otherwise, and always after a control
was strengthened, ``--rerun-controls`` runs the task controls with ``meta.tol = 3 * layer_tol``
(``C/controls_at_margin.json``; meta.json restored byte for byte). The rule is fixed; a control no
check catches there is listed in ``weak_controls`` with its weakest cases and is strengthened in
``T/controls/<name>/``: a larger perturbation of the same bug, never a different bug or a removed control.
``--write`` puts ``tol`` / ``numerics.layer_tol`` / ``numerics.layer_tol_derivation`` into
``T/meta.json`` and re-pins the task; with ``--rerun-controls`` it then re-records the controls at
the new tol, and a failed re-record or a control no longer recorded restores the old tol and records.
GPU runs use verify_freeze --controls-only under the task's GPU lock (``GPU_LOCK`` / ``GPU_POOL`` /
``MK_TP_GROUPS`` from the environment override ``freeze_spec.json``). Writes ``C/calibration.json`` and
prints ``CONTRACT_CALIBRATE: PASS|FAIL``.

check-refs and calibrate record the sha of ``ref_stages.py`` / ``stages.json`` they ran (and check-refs
the oracle fingerprint, for ``freeze_layer.py collect --reuse-refs``). ``finish`` passes only when
check-refs and calibrate --write both passed on all captured steps with the files as they are now,
meta.json holds the calibrated tol, and no stage-dir file exceeds 50MB; it writes ``C/finish.json``
(the JSON it prints) and ``CONTRACT_FINISH: PASS|FAIL`` on stderr. ``finish.json`` also records
``draft_diff`` (O2): per stage, the lines its ``def <stage id>`` changed against the draft's untouched
``C/draft_ref_stages.py`` and whether its numerics changed against ``draft_stages.json`` -- a record only,
never part of the verdict.

Template requests are kept: ``draft`` also writes ``C/draft_stages.json`` (the untouched draft). check-refs
and finish fail when a stage that requested a ``template`` in the draft has none in ``stages.json`` and
no ``template_skip`` -- a checkable reason starting ``derive rejects:``, ``resolve fails:``, ``cut
changed: <new stage ids>``, ``no template:`` or ``fit fails:`` (C/fit_params.json records the stage
``uncovered`` for the current files) -- and, when the stage ids differ from the draft's, when a new stage has
neither. Without ``draft_stages.json`` (an older contract) the check is skipped. check-refs also records which
template switches the reference reads through ``ref_stage_lib.TemplateParams`` (``template_binding``) and warns
about template stages that read none (fit-params cannot vary them); finish records what fit-params did
(``fit_params``). Both are records, never part of a verdict.

TP all-reduce rounding (W4.3): ``L.round_to(L.allreduce(parts), "bf16", <literal>)`` rounds with the current
stage's stages.json ``allreduce.round`` (``ref_stage_lib.ar_stage_of``: the enclosing ``def <stage id>`` of the
module's ``_STAGES``, else the one all-reduce stage of the check being run, ``ar_context``), recorded as a
``(sid, "@allreduce.round")`` read; a literal that differs from stages.json is a check-refs warning. For every
stage with ``tp`` > 1 and ``allreduce.round``, check-refs records ``ar_evidence`` (``AR_RULE``): per element of
the captured all-reduce output, agreement with the truncated vs the round-to-nearest-even sum of the reference's
one unrounded total, and a decision (``rne`` / ``trunc`` / ``inconclusive``; decisive only when the reference bias
the counts imply is near zero under exactly one rounding, :func:`ar_decide`). A record: it never changes ``ok``,
a tol or a case; fit-params auto reads it (contract_fit.py).

``C/native_sources.json`` (optional, not part of the refs sha) points each stage's author at the
framework kernels that compute it, to read and never import: ``{"<stage id>": [{"file": "<absolute
path>", "symbol": "<function / kernel>", "what": "<the part of the stage it does>"}]}``. A split part
without an entry inherits the one of the stage it replaced. ``finish`` fails on a malformed entry or a
missing file and warns on a symbol not in its file or on no native_sources.json at all.

``C/refusals.json`` (design v3 §7.3 #1, written by the Contract): ``{"schema": "mk_refusals/1", "refusals":
[{"what", "reason", "fallback": "native"}]}``, possibly empty. ``finish`` fails when it is missing or malformed
and returns the list as ``refusals`` (handback.py builds support.json's refusals from it).
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import contextlib
import json
import math
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHT_KINDS = ("params", "buffers", "attrs", "deep")
MEASURED_X, NOISE_X, CONTROL_MARGIN = 4.0, 4.0, 3.0


def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _write_json(path, obj):
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)
        fh.write("\n")
    os.replace(tmp, path)


REF_FILES = ("ref_stages.py", "stages.json")


def refs_sha(contract):
    """sha256 of the contract's ``ref_stages.py`` and ``stages.json`` ({file: sha or None})."""
    import hashlib
    out = {}
    for f in REF_FILES:
        try:
            with open(os.path.join(os.path.abspath(contract), f), "rb") as fh:
                out[f] = hashlib.sha256(fh.read()).hexdigest()
        except OSError:
            out[f] = None
    return out


def _load_task_module(task, name):
    """A module vendored in the task dir (pinned with it), loaded by path."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"_cs_task_{name}", os.path.join(task, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def oracle_fingerprint(task):
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import freeze_layer
    return freeze_layer.oracle_fingerprint(os.path.abspath(task))


def _torch():
    import torch
    return torch


def _lib():
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import ref_stage_lib
    return ref_stage_lib


def walk(x):
    """Every tensor inside nested lists / tuples / dicts."""
    torch = _torch()
    if torch.is_tensor(x):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from walk(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from walk(v)


def describe(x):
    torch = _torch()
    if torch.is_tensor(x):
        return f"{tuple(x.shape)}:{str(x.dtype).replace('torch.', '')}"
    if isinstance(x, dict):
        return {k: describe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [describe(v) for v in x]
    return x if x is None or isinstance(x, (int, float, bool, str)) else type(x).__name__


# ---------------------------------------------------------------------------
# Session: the captured layer, per rank
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _gpu_group(task, tp):
    """For a CPU command on a ``weights_source: checkpoint`` task (its weights are rebuilt on the task's GPUs): when the
    caller holds no GPU (no HIP_VISIBLE_DEVICES), lease a whole TP group of the task (``MK_TP_GROUPS`` / meta.tp_groups,
    within ``GEAK_GPU_ALLOWED`` when set) with tp_group_lock's flocks -- the same lock files, members in ascending order
    as gpu_lock.sh + tp_group_lock widen take them -- and expose it as HIP_VISIBLE_DEVICES for the duration. A caller
    that already holds a leader or a group is left alone."""
    if os.environ.get("HIP_VISIBLE_DEVICES", "").strip():
        yield
        return
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        import tp_group_lock as TL
    finally:
        sys.path.pop(0)
    allowed = {int(x) for x in os.environ.get("GEAK_GPU_ALLOWED", "").replace("+", ",").split(",") if x.strip()}
    groups = [g for g in TL.load_groups(task) if len(g) == int(tp) and (not allowed or set(g) <= allowed)]
    if not groups:
        raise RuntimeError(f"{task}: weights_source checkpoint needs a TP{tp} group of GPUs (MK_TP_GROUPS / meta.tp_groups"
                           f"{', within GEAK_GPU_ALLOWED' if allowed else ''}); none found")
    lease, err = None, None
    for g in groups:                                  # a group that is free right now
        try:
            lease = TL.GroupLease(g, wait_s=0).acquire()
            break
        except Exception as exc:  # noqa: BLE001  (busy / not idle: try the next group)
            err = exc
    if lease is None:
        # none free: QUEUE for the first group the way gpu_lock.sh + tp_group_lock widen do -- a blocking flock on the
        # leader (the kernel's waiter queue; polling with LOCK_NB starves behind the blocking gpu_lock.sh waiters), then
        # the other members (held only by commands that also hold the leader, so they free up behind it)
        lease = _queue_group(groups[0], float(os.environ.get(CKPT_LEASE_WAIT_ENV) or CKPT_LEASE_WAIT_S), TL)
        if lease is None:
            raise RuntimeError(f"{task}: no TP group of {groups} could be leased for the checkpoint weights within "
                               f"{os.environ.get(CKPT_LEASE_WAIT_ENV) or CKPT_LEASE_WAIT_S}s ({CKPT_LEASE_WAIT_ENV}); "
                               f"last: {err}")
    old = os.environ.get("HIP_VISIBLE_DEVICES")
    os.environ["HIP_VISIBLE_DEVICES"] = ",".join(str(x) for x in lease.members)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("HIP_VISIBLE_DEVICES", None)
        else:
            os.environ["HIP_VISIBLE_DEVICES"] = old
        lease.release()


CKPT_LEASE_WAIT_ENV, CKPT_LEASE_WAIT_S = "MK_CKPT_LEASE_WAIT", 3600


class _Lease:
    """The leader's flock fd + the other members' GroupLease, released together (``members`` = the whole group)."""

    def __init__(self, members, fd, rest):
        self.members, self._fd, self._rest = list(members), fd, rest

    def release(self):
        if self._rest is not None:
            self._rest.release()
            self._rest = None
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None


def _queue_group(group, wait_s, TL):
    """Blocking flock on the group's leader (lowest id) with a deadline (SIGALRM; the main thread only -- elsewhere the
    non-blocking poll), the leader's idle check (as gpu_lock.sh), then GroupLease on the other members. None on timeout."""
    import signal
    import threading
    members = sorted(int(x) for x in group)
    lock_dir = os.environ.get(TL.LOCK_DIR_ENV, TL.DEFAULT_LOCK_DIR)
    os.makedirs(lock_dir, exist_ok=True)
    fd = os.open(os.path.join(lock_dir, f"gpu_{members[0]}.lock"), os.O_WRONLY | os.O_CREAT, 0o666)
    try:
        if threading.current_thread() is threading.main_thread():
            def _timeout(*_a):
                raise TimeoutError
            prev = signal.signal(signal.SIGALRM, _timeout)
            signal.alarm(max(1, int(wait_s)))
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, prev)
        else:                                         # no SIGALRM off the main thread: poll until the deadline
            import time
            deadline = time.monotonic() + wait_s
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError
                    time.sleep(0.2)
    except (TimeoutError, OSError):
        os.close(fd)
        return None
    lease = _Lease(members, fd, None)
    try:
        if os.environ.get("GEAK_GPU_REQUIRE_IDLE", "1") == "1":
            import time
            t0 = time.monotonic()
            while not TL._is_idle(members[0]):  # noqa: SLF001
                if time.monotonic() - t0 >= float(os.environ.get("GEAK_GPU_SETTLE_S", "30")):
                    raise RuntimeError(f"GPU {members[0]} shows foreign work; refusing to use it")
                time.sleep(0.25)
        lease._rest = TL.GroupLease(members[1:]).acquire() if len(members) > 1 else None
    except Exception:
        lease.release()
        raise
    return lease


class Session:
    """Read-only view of a frozen layer task: captured steps, boundaries, extras and weights."""

    def __init__(self, task):
        self.task = os.path.abspath(task)
        self.meta = _json(os.path.join(self.task, "meta.json"), {}) or {}
        self.tp = int(self.meta.get("tp") or 1)
        self.ranks = list(range(self.tp))
        self._io, self._ids, self._w = {}, {}, {}

    def io(self, rank):
        if rank not in self._io:
            if str(self.meta.get("ut_mode") or "dump") == "lite":
                self._io[rank] = self._lite_ref(rank)
            else:
                path = os.path.join(self.task, "reference_io", f"rank{rank}.pt")
                self._io[rank] = _torch().load(path, map_location="cpu", weights_only=False)
            self._ids[rank] = {id(t) for t in walk(self._io[rank].get("steps"))}
        return self._io[rank]

    def _lite_ref(self, rank):
        """UT-lite: the live reference of ``rank`` (the native layer on the manifest's seeded inputs), from the
        task's generator cache (``synth_ref.py``, vendored in the task). The CPU commands never generate it:
        a missing or stale cache is an error naming the GPU command that builds it."""
        sr = _load_task_module(self.task, "synth_ref")
        ref = sr.cached(self.task, self.meta, rank)
        if ref is None:
            raise RuntimeError(sr.missing_message(self.task))
        return ref

    @property
    def n_steps(self):
        return len(self.io(0).get("steps") or [])

    def step(self, rank, i):
        """``{"args", "kwargs", "out", "extra", "boundaries"}`` of captured step ``i``."""
        return self.io(rank)["steps"][i]

    def boundary(self, rank, i, name, call=0):
        """``{"args", "kwargs", "out"}`` of the ``call``-th call of submodule ``name`` in step ``i``."""
        calls = (self.step(rank, i).get("boundaries") or {}).get(name)
        if not calls:
            raise KeyError(f"boundary {name!r} not captured (captured: {sorted(self.step(rank, i).get('boundaries') or {})})")
        return calls[call]

    def extra(self, rank, i):
        return self.step(rank, i).get("extra") or {}

    def _checkpoint_weights(self):
        """True for a UT-lite task whose weights come from the checkpoint (``weights_source: checkpoint``, U10): no
        ``layer_weights/rank{r}.pt`` exists; the loaded tensors are rebuilt on the task's GPUs and handed over in
        memory (``prefix_live.fetch_weights``; the command runs under the GPU lock)."""
        man = _json(os.path.join(self.task, "ut_manifest.json"), {}) or {}
        return man.get("weights_source") == "checkpoint"

    def weights(self, rank):
        """The rank's loaded layer tensors by name (params, buffers, attrs and deep paths together)."""
        if rank not in self._w:
            if self._checkpoint_weights():
                # the framework's generator rebuilds them (an SGLang task: its SGLang workers, prefix_live_sglang)
                sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
                try:
                    import frameworks
                finally:
                    sys.path.pop(0)
                gen = "prefix_live_sglang" if frameworks.name_of(self.meta) == "sglang" else "prefix_live"
                with _gpu_group(self.task, self.tp):
                    payloads = _load_task_module(self.task, gen).fetch_weights(self.task)
            else:
                path = os.path.join(self.task, "layer_weights", f"rank{rank}.pt")
                payloads = {rank: _torch().load(path, map_location="cpu", weights_only=False, mmap=True)}
            for r, payload in payloads.items():
                flat = {}
                for kind in WEIGHT_KINDS:
                    for name, t in (payload.get(kind) or {}).items():
                        flat.setdefault(name, t)
                self._w[r] = flat
        return self._w[rank]

    def w(self, rank, name):
        ws = self.weights(rank)
        if name not in ws:
            near = sorted(n for n in ws if name.split(".")[-1] in n)[:8]
            raise KeyError(f"rank {rank}: no layer tensor {name!r} (similar: {near})")
        return ws[name]

    def is_captured(self, rank, t):
        self.io(rank)
        return id(t) in self._ids[rank]


class ProbeSession(Session):
    """``Session`` with extra, synthetic steps: a probe call's key maps to
    ``{rank: {"extra": ..., "args": ..., "kwargs": ..., "out": ...}}``. Weights, ranks and captured steps
    are the layer task's. A reference that reads a captured boundary of a probe call fails: on probed data
    a stage's reference may only use its inputs, its weights and the call's extra (KV window, scales).
    ``stage_probe.py`` judges a layer kernel's probed ports with it; ``check_stage_io`` (check-refs) runs every
    stage reference under the same rule on the captured steps (:meth:`view`, :meth:`add_captured`)."""

    # A probe call's step index: past every captured step (a reference may take its step argument as the
    # captured step's index, e.g. ``int(i)`` in a memo tag; an index that missed this session's override would
    # raise instead of reading a captured step).
    KEY_BASE = 1 << 30

    def __init__(self, task):
        super().__init__(task)
        self.calls = {}
        self.keys = {}

    @classmethod
    def view(cls, base):
        """A ProbeSession over the open Session ``base``: the same task, and the capture and weights ``base`` has
        loaded or loads later (the caches are shared, nothing is read twice); no probe call yet."""
        P = cls.__new__(cls)
        P.__dict__.update(vars(base))
        P.calls, P.keys = {}, {}
        return P

    def add(self, key, per_rank):
        """Register a probe call (``key``: the judge's hashable ident) as a new synthetic step; returns its int index
        (``keys`` maps the ident to its latest index)."""
        i = self.KEY_BASE + len(self.calls)
        self.keys[key] = i
        self.calls[i] = per_rank
        return i

    def add_captured(self, i):
        """Captured step ``i`` as a probe call: on every rank its ``extra`` and nothing else of the capture (no
        args, kwargs, out or boundaries), which is all a probe call gives a reference besides its inputs. Returns
        the call's index (one per captured step)."""
        key = ("captured", int(i))
        if key not in self.keys:
            self.add(key, {r: {"extra": super(ProbeSession, self).extra(r, i), "args": [], "kwargs": {}, "out": None}
                           for r in self.ranks})
        return self.keys[key]

    def step(self, rank, i):
        if i in self.calls:
            return self.calls[i][rank]
        return super().step(rank, i)

    def boundary(self, rank, i, name, call=0):
        if i in self.calls:
            raise KeyError(f"probe call: the reference reads captured boundary {name!r}; on probed data a stage "
                           f"reference may only use its inputs, weights and the call's extra")
        return super().boundary(rank, i, name, call)


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------

def compare(captured, ref, numerics):
    """(ok, err): ``err`` is ``max_rel_err`` (the smallest tol the native output passes at), or the
    count of differing elements for an exact (``max_abs: 0``) output."""
    torch = _torch()
    if numerics.get("index_set"):
        # An unordered index set (a sparse indexer's top-k): judged as a set against the float64 scores of
        # every candidate with their bands, ref [rows, 3, N] (ref_stage_lib.index_set_violations); err is
        # the count of offending places, like an exact output's count of differing elements.
        bad = _lib().index_set_violations(captured, ref)
        return bad == 0, float(bad)
    if tuple(captured.shape) != tuple(ref.shape):
        raise ValueError(f"shape mismatch: captured {tuple(captured.shape)} vs ref {tuple(ref.shape)}")
    if numerics.get("max_abs") == 0.0:
        a = captured.contiguous().view(torch.uint8)
        b = ref.to(captured.dtype).contiguous().view(torch.uint8)
        bad = int((a != b).sum())
        return bad == 0, float(bad)
    err = _lib().max_rel_err(captured, ref)
    return math.isfinite(err) and err <= float(numerics["tol"]), err


def compare_index_scores(captured, selection, ref, numerics):
    """(ok, err) of an index set's per-place scores output (``numerics["index_set_scores"] = {"of":
    <the index-set output>}``): ``captured`` [rows, k] aligned with that output's ``selection``, judged at
    ``numerics["tol"]`` against the float64 scores of the selected candidates in ``ref`` [rows, 3, N]
    (``ref_stage_lib.index_set_scores_err``)."""
    err = _lib().index_set_scores_err(captured, selection, ref)
    return math.isfinite(err) and err <= float(numerics["tol"]), err


def is_count_numerics(numerics):
    """True when an output's error is a count of offending elements (exact or index-set), not err / tol."""
    return numerics.get("max_abs") == 0.0 or bool(numerics.get("index_set"))


def load_contract(contract):
    contract = os.path.abspath(contract)
    stages = _json(os.path.join(contract, "stages.json"))
    if stages is None:
        raise SystemExit(f"{contract}/stages.json missing or not JSON")
    path = os.path.join(contract, "ref_stages.py")
    if not os.path.isfile(path):
        raise SystemExit(f"{path} missing")
    _lib()
    sys.path.insert(0, contract)
    spec = importlib.util.spec_from_file_location("ref_stages", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return stages, mod


@contextlib.contextmanager
def isolated_contract(contract):
    """``(stages, mod)`` of a contract dir like :func:`load_contract`, for as long as the ``with`` block runs; on
    exit its ``sys.path`` entry and every module it brought into ``sys.modules`` from that dir are dropped, so the
    next copy of a contract (fit-params evaluates candidate copies one after the other) imports its own siblings."""
    contract = os.path.abspath(contract)
    before = set(sys.modules)
    stages, mod = load_contract(contract)
    try:
        yield stages, mod
    finally:
        with contextlib.suppress(ValueError):
            sys.path.remove(contract)
        for name in set(sys.modules) - before:
            f = getattr(sys.modules.get(name), "__file__", None) or ""
            if f and os.path.abspath(f).startswith(contract + os.sep):
                sys.modules.pop(name, None)


def load_contract_isolated(contract):
    """:func:`load_contract` that leaves no ``sys.path`` entry or sibling module of ``contract`` behind (a
    reference that imports a sibling lazily, at run time, needs :func:`isolated_contract` instead)."""
    with isolated_contract(contract) as got:
        return got


def stage_list(stages):
    return stages.get("stages", []) if isinstance(stages, dict) else list(stages)


def effective_stages(stages):
    """The stages in layer order after splits (layer_architect PHASE=split appends the parts and marks
    the old stage ``replaced_by: [part ids]``): a replaced stage gives way to its parts, at its place and
    in the listed order; a part may itself be replaced."""
    lst = stage_list(stages)
    by_id = {s.get("id"): s for s in lst}

    def parts_of(s):
        rb = s.get("replaced_by") or []
        return [rb] if isinstance(rb, str) else list(rb)

    is_part = {p for s in lst for p in parts_of(s)}
    out, seen = [], set()

    def put(s):
        if s.get("id") in seen:
            return
        seen.add(s.get("id"))
        if not parts_of(s):
            out.append(s)
        for p in parts_of(s):
            if p not in by_id:
                raise ValueError(f"stage {s.get('id')} is replaced_by {p!r}, which stages.json does not list")
            put(by_id[p])

    for s in lst:
        if s.get("id") not in is_part:
            put(s)
    return out


NATIVE_SOURCES = "native_sources.json"


def load_native_sources(contract):
    """``{stage id: [{file, symbol, what}]}`` from the contract's native_sources.json ({} without one).

    Not one of REF_FILES: editing it leaves check-refs, calibrate and the stage pins valid."""
    ns = _json(os.path.join(os.path.abspath(contract), NATIVE_SOURCES), {})
    return ns if isinstance(ns, dict) else {}


def native_sources_for(ns, stages, sid):
    """The entries of stage ``sid``; a split part without its own inherits those of the stage it replaced."""
    seen = set()
    while sid not in seen:
        seen.add(sid)
        if ns.get(sid):
            return list(ns[sid])
        parent = next((s.get("id") for s in stage_list(stages)
                       if sid in ([s["replaced_by"]] if isinstance(s.get("replaced_by"), str)
                                  else s.get("replaced_by") or [])), None)
        if parent is None:
            return []
        sid = parent
    return []


def native_sources_problems(contract, task=None):
    """(problems, warnings) of native_sources.json: entries well formed, their files exist; a symbol not
    found in its file is a warning."""
    contract = os.path.abspath(contract)
    path = os.path.join(contract, NATIVE_SOURCES)
    if not os.path.exists(path):
        return [], [f"no {NATIVE_SOURCES}: the stage authors get no native kernel source to read"]
    ns = _json(path)
    if not isinstance(ns, dict):
        return [f"{NATIVE_SOURCES} is not a JSON object {{stage id: [{{file, symbol, what}}]}}"], []
    ids = {s.get("id") for s in stage_list(_json(os.path.join(contract, "stages.json"), []) or [])}
    problems, warnings = [], []
    # W2: a symbol the run-local re-identification renamed in the entry's own cited file (C/run_aliases.json
    # symbol), read only when it exists and was identified on this task's weight index (``task``, else the task
    # the file records)
    ra = None
    if os.path.isfile(os.path.join(contract, "run_aliases.json")):
        import contract_identify as CI
        ra, _ = CI.load_run_aliases(contract)
        t = task or (ra or {}).get("task")
        if ra is not None and t and CI.check_task(ra, t):
            ra = None
    for sid, entries in ns.items():
        if sid not in ids:
            problems.append(f"{NATIVE_SOURCES}: {sid!r} is not a stage of stages.json")
        if not isinstance(entries, list):
            problems.append(f"{NATIVE_SOURCES}: {sid}: not a list")
            continue
        for i, e in enumerate(entries):
            where = f"{NATIVE_SOURCES}: {sid}[{i}]"
            if not isinstance(e, dict) or not all(isinstance(e.get(k), str) and e[k].strip()
                                                  for k in ("file", "symbol", "what")):
                problems.append(f"{where}: needs non-empty strings file, symbol, what")
                continue
            if not os.path.isabs(e["file"]) or not os.path.isfile(e["file"]):
                problems.append(f"{where}: {e['file']} is not an existing absolute path")
                continue
            with open(e["file"], errors="replace") as fh:
                text = fh.read()
            if not symbol_in_source(e["symbol"], text):
                if ra is not None and symbol_in_source(
                        CI.alias_symbol(e["symbol"], ra, cited=e.get("cited"), file=e["file"])[0], text):
                    continue    # found under its run-local alias (identify_report.json says why)
                warnings.append(f"{where}: {e['symbol']!r} does not occur in {e['file']}")
    return problems, warnings


def symbol_in_source(symbol, text):
    """Whether ``symbol`` names code in ``text``: every name it lists (``A.f, g`` / ``A / B``) occurs,
    a dotted ``Class.method`` by its last part (the source has ``def method`` inside ``class Class``)."""
    if symbol in text:
        return True
    symbol = re.sub(r"\([^()]*\)", " ", symbol)          # "(softmax)", "()": annotations, not names
    names = [n.strip().strip("()") for n in re.split(r"[,/;]|\s+or\s+|\s+", symbol) if n.strip().strip("()")]
    names = [n.rsplit(".", 1)[-1] for n in names if n]
    return bool(names) and all(n in text for n in names)


def stage_numerics(stage, name):
    n = stage.get("numerics") or {}
    if isinstance(n.get(name), dict):
        return n[name]
    if "tol" in n or "max_abs" in n:
        return n
    raise KeyError(f"stage {stage.get('id')}: no numerics for output {name!r}")


def run_check(S, fn, numerics_of, steps, observe=None):
    """Run one check over ``steps``; returns ``{cases, max_err, worst, failures, errors}``. ``observe`` (fit-params;
    check-refs' all-reduce evidence): called as ``observe(step, rank, name, captured, ref, numerics, ok, err)`` for
    every compared case; it does not change the result."""
    res = {"cases": 0, "max_err": 0.0, "worst": None, "failures": [], "errors": []}
    for i in steps:
        try:
            got = list(fn(S, i))
        except Exception as exc:  # the reference is the agent's code: report, do not crash
            res["errors"].append(f"step {i}: {type(exc).__name__}: {exc}")
            continue
        if not got:
            res["errors"].append(f"step {i}: the check returned nothing")
        for item in got:
            try:
                rank, name, ref, captured = item
            except (TypeError, ValueError):
                res["errors"].append(f"step {i}: expected (rank, name, ref, captured), got {type(item).__name__}")
                continue
            if not S.is_captured(rank, captured):
                res["errors"].append(f"step {i} rank {rank} {name}: `captured` is not a tensor of the capture "
                                     "(pass the object the Session returned, not a copy or a computed value)")
                continue
            ref = _lib().ar_rank_view(ref, rank)   # W8: a self_first AR reference per rank; else ref itself
            try:
                num = numerics_of(name)
                ok, err = compare(captured, ref, num)
            except Exception as exc:
                res["errors"].append(f"step {i} rank {rank} {name}: {type(exc).__name__}: {exc}")
                continue
            res["cases"] += 1
            if observe is not None:
                observe(i, rank, name, captured, ref, num, ok, err)
            if err >= res["max_err"]:
                res["max_err"], res["worst"] = err, {"step": i, "rank": rank, "output": name}
            if not ok:
                res["failures"].append({"step": i, "rank": rank, "output": name, "err": err,
                                        "bound": num.get("tol", num.get("max_abs"))})
    res["ok"] = res["cases"] > 0 and not res["failures"] and not res["errors"]
    res["failures"] = res["failures"][:20]
    res["errors"] = res["errors"][:20]
    return res


def _layer_compare():
    sys.path.insert(0, HERE)
    try:
        import layer_compare
    finally:
        sys.path.pop(0)
    return layer_compare


def native_aux(S, i, cmp):
    """(stream_in, router_gap) of captured step ``i``, as the task's unittest sees them for the native run."""
    torch = _torch()
    st = S.step(0, i)
    a, kw = list(st.get("args") or []), dict(st.get("kwargs") or {})
    def arg(j, name):
        return a[j] if j < len(a) else kw.get(name)
    hidden, residual = arg(int(cmp["hidden_arg"]), "hidden_states"), arg(int(cmp["residual_arg"]), "residual")
    s = hidden.double() + residual.double() if residual is not None else hidden.double()
    rows = s.reshape(-1, s.shape[-1]).shape[0]
    return s, router_gap(S, i, cmp, rows)


def router_gap(S, i, cmp, rows):
    """float64 router gap per token of captured step ``i`` (NaN without ``cmp.router``), from rank 0's router
    input boundary, as the unittest's native side gives it (``RouterTap``: every rank takes rank 0's logits)."""
    torch = _torch()
    r = cmp.get("router")
    if not r:
        return torch.full((rows,), float("nan"), dtype=torch.float64)
    x = S.boundary(0, i, r["input_boundary"])["args"][0].double().reshape(rows, -1)
    return _layer_compare().router_gaps(x @ S.w(0, f"{r['module']}.weight").double().t(), topk=int(r["topk"]),
                                        scoring=r.get("scoring", "softmax"),
                                        bias=S.w(0, r["bias"]) if r.get("bias") else None,
                                        n_group=int(r.get("n_group") or 0), topk_group=int(r.get("topk_group") or 0))


def _forward_arg(step, io, j):
    """Forward parameter ``j`` of a captured call (positional, else keyword by its ``meta.io`` name)."""
    a = list(step.get("args") or [])
    if j < len(a):
        return a[j]
    name = next((x.get("name") for x in (io or {}).get("args") or [] if int(x.get("index", -1)) == j), None)
    return (step.get("kwargs") or {}).get(name)


def carried_aux(S, i, cmp, rank=0):
    """The native side's aux of captured step ``i`` on ``rank`` under ``meta.compare`` form ``carried``, as the
    unittest's ``compare_call`` gives it (``layer_compare.carried_err``): the base of every increment output in
    order -- the captured boundary output its ``base`` names (the native fold the unittest taps), else the
    paired input -- then the router gap (``router_gap``) and no near-tie alternative (None: the capture
    has none; ``run_layer_carried`` decides which near-tie tokens are not compared on the branch)."""
    st = S.step(rank, i)
    io = S.meta.get("io") or cmp.get("io") or {}
    bases = []
    for o in cmp.get("outputs") or []:
        if o.get("rule") != "increment":
            continue
        b = o.get("base") or {}
        if "module" in b:
            bases.append(list(walk(S.boundary(rank, i, b["module"], call=int(b.get("call", 0)))["out"]))[
                int(b.get("out", 0))])
        else:
            bases.append(_forward_arg(st, io, int(o["arg"])))
    outs = list(walk(st.get("out")))
    k = cmp.get("branch")
    ref = outs[int(k)] if k is not None and int(k) < len(outs) else (outs[0] if outs else None)
    rows = ref.reshape(-1, ref.shape[-1]).shape[0] if ref is not None and ref.dim() else 1
    return tuple(bases) + (router_gap(S, i, cmp, rows), None)


# LAYER item name for the reference's own router choice under ``meta.compare`` form ``carried``:
# ``(rank, ROUTER_TOPK, ids [tokens, topk], None)`` -- the experts the reference routed each token to.
ROUTER_TOPK = "router_topk"


def captured_topk(S, i, cmp, rows):
    """Expert ids [rows, topk] the captured router input of step ``i`` picks (rank 0's ``input_boundary``
    against the router weight, float64, the scores ``router_gap`` reads), or None without ``cmp.router``."""
    r = cmp.get("router")
    if not r:
        return None
    lc = _layer_compare()
    x = S.boundary(0, i, r["input_boundary"])["args"][0].double().reshape(rows, -1)
    scores = lc.choice_scores(x @ S.w(0, f"{r['module']}.weight").double().t(), scoring=r.get("scoring", "softmax"),
                              bias=S.w(0, r["bias"]) if r.get("bias") else None,
                              n_group=int(r.get("n_group") or 0), topk_group=int(r.get("topk_group") or 0))
    return scores.topk(int(r["topk"]), dim=-1).indices


def tie_excused(gap, tie_rel, ref_ids, cap_ids):
    """Per token: a near tie (``gap < tie_rel``) on which the reference's routing ``ref_ids`` differs from the
    captured routing ``cap_ids`` (as sets). Only such a token is not compared on the branch: there the
    reference took the other side of the tie and the capture has no output for it (the unittest compares
    with its native alternative). A near-tie token the reference routed as captured, or for which LAYER
    reported no routing (no ``ROUTER_TOPK`` item), is compared like any other."""
    torch = _torch()
    g = gap.double().reshape(-1) if gap is not None else None
    if g is None or tie_rel <= 0:
        return torch.zeros(0 if g is None else g.numel(), dtype=torch.bool)
    tie = g < tie_rel
    if ref_ids is None or cap_ids is None or not bool(tie.any()):
        return torch.zeros_like(tie)
    a = torch.as_tensor(ref_ids).long().reshape(g.numel(), -1).sort(-1).values
    b = cap_ids.long().reshape(g.numel(), -1).sort(-1).values
    if a.shape != b.shape:
        raise ValueError(f"LAYER's {ROUTER_TOPK} has shape {tuple(a.shape)}, the router picks {tuple(b.shape)}")
    return tie & (a != b).any(-1)


def _layer_items(got, rank, captured):
    """LAYER's (ref, captured output index) pairs of ``rank``: each item matched to the captured output it
    passes (by identity), else, when none matches, in the layer's return order (``ROUTER_TOPK`` items are
    not outputs)."""
    items = [g for g in got if g[0] == rank and g[1] != ROUTER_TOPK]
    idx = [next((k for k, c in enumerate(captured) if g[3] is c), None) for g in items]
    if items and all(k is not None for k in idx):
        return {k: g[2] for k, g in zip(idx, items)}
    return {k: g[2] for k, g in enumerate(items[:len(captured)])}


def run_layer_carried(S, fn, tol, steps, cmp):
    """``run_layer`` under ``meta.compare`` form ``carried``: per step and rank LAYER returns, every captured
    output judged by ``layer_compare.carried_err`` with the native side's aux (``carried_aux``), as the
    unittest's ``h.correct`` judges a candidate; one case per step, its error the worst over the ranks LAYER
    returns.

    Near-tie tokens (router gap below ``tie_rel``): the unittest compares such a token's branch with the
    nearer of the native output and its native alternative; the capture has no alternative, so a token is
    not compared on the branch only where LAYER shows that the reference took the other side of the tie
    (``tie_excused``: its ``ROUTER_TOPK`` ids differ from the captured router input's top-k). Every other
    near-tie token is judged like any token -- skipping them all would leave the branch of a one-token step
    unchecked whenever its gap is small. ``tie_tokens``: tokens not compared; ``tie_steps``: per step with
    near-tie tokens, how many and how many were not compared."""
    lc = _layer_compare()
    torch = _torch()
    tie = float((cmp.get("router") or {}).get("tie_rel") or 0.0)
    n = len(cmp.get("outputs") or [])
    res = {"cases": 0, "max_err": 0.0, "worst": None, "failures": [], "errors": [], "tie_tokens": 0,
           "tie_steps": []}
    for i in steps:
        try:
            got = list(fn(S, i))
            ranks = sorted({g[0] for g in got if g[1] != ROUTER_TOPK})
            if not ranks:
                raise ValueError("LAYER returned nothing")
            routed = {g[0]: g[2] for g in got if g[1] == ROUTER_TOPK}
            err, worst_rank, ties, near = -1.0, ranks[0], 0, 0
            for r in ranks:
                captured = list(walk(S.step(r, i)["out"]))
                if len(captured) != n:
                    raise ValueError(f"rank {r}: the capture has {len(captured)} outputs, meta.compare {n}")
                by_k = _layer_items(got, r, captured)
                if sorted(by_k) != list(range(n)):
                    raise ValueError(f"rank {r}: LAYER must return every one of the layer's {n} outputs "
                                     f"(got outputs {sorted(by_k)})")
                aux = carried_aux(S, i, cmp, r)
                gap = aux[-2]
                if tie > 0 and gap is not None:
                    g = gap.double().reshape(-1)
                    near = max(near, int((g < tie).sum()))
                    ref_ids = routed.get(r, next(iter(routed.values()), None))
                    cap = captured_topk(S, i, cmp, g.numel()) if bool((g < tie).any()) and ref_ids is not None \
                        else None
                    exc = tie_excused(g, tie, ref_ids, cap)
                    # carried_err skips the tokens whose gap is below tie_rel: only the excused ones
                    aux = tuple(aux[:-2]) + (torch.where(exc, torch.zeros_like(g), torch.full_like(g, math.inf)),
                                             aux[-1])
                e, t = lc.carried_err([by_k[k] for k in range(n)], captured, aux, cmp, tie_rel=tie)
                e = e if math.isfinite(e) else math.inf
                if e > err:
                    err, worst_rank = e, r
                ties = max(ties, t)
        except Exception as exc:
            res["errors"].append(f"step {i}: {type(exc).__name__}: {exc}")
            continue
        res["cases"] += 1
        res["tie_tokens"] += ties
        if near:
            res["tie_steps"].append({"step": i, "near_tie": near, "not_compared": ties})
        if err >= res["max_err"]:
            res["max_err"], res["worst"] = err, {"step": i, "rank": worst_rank, "output": "layer (carried)"}
        if not (math.isfinite(err) and err <= tol):
            res["failures"].append({"step": i, "rank": worst_rank, "output": "layer", "err": err, "bound": tol})
    res["ok"] = res["cases"] > 0 and not res["failures"] and not res["errors"]
    res["failures"], res["errors"] = res["failures"][:20], res["errors"][:20]
    return res


def _topk_out():
    """``topk_out.py`` of this checkout (the returned-top-k judgment, U3), loaded by path."""
    m = sys.modules.get("_cs_topk_out")
    if m is None:
        spec = importlib.util.spec_from_file_location("_cs_topk_out", os.path.join(HERE, "topk_out.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        sys.modules["_cs_topk_out"] = m
    return m


def _same_storage(a, b):
    try:
        return a is b or a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    except Exception:  # noqa: BLE001
        return False


def layer_topk_out(S, i, items):
    """U3: ``(n_bad, rows, notes)`` of LAYER's ``(0, "topk_out", reference, captured)`` item of step ``i`` judged
    against the capture's own returned top-k (``extra.topk_out.positions``) by the layer UT's rule
    (``topk_out.set_mismatch``: per-row multiset equality in sequence-position space, the -1 count included; an
    entry < -1 is bad). Raises (an error of the check, never a pass) when LAYER yields no topk_out item, its
    reference is None / not an integer [w, k] tensor, it shares the captured tensor's storage (the reference must be
    composed from the indexer stages, not copied from the capture), or the step has no captured own top-k."""
    T = _topk_out()
    hits = [g for g in items if len(g) >= 3 and g[1] == "topk_out"]
    if len(hits) != 1:
        raise ValueError(f"the layer returns its own top-k (meta.compare.topk_out) but LAYER yields {len(hits)} rank-0 "
                         "'topk_out' items (want exactly one: (0, \"topk_out\", reference positions [w, k], captured))")
    ref = hits[0][2]
    cap = ((S.step(0, i).get("extra") or {}).get("topk_out") or {}).get("positions")
    if not (T.is_index(cap) and cap.dim() == 2):
        raise ValueError("the captured step has no own returned top-k (extra.topk_out.positions): re-capture")
    if ref is None or not (T.is_index(ref) and ref.dim() == 2):
        raise ValueError(f"LAYER's topk_out reference is {type(ref).__name__}, not an integer [w, k] tensor of "
                         "sequence positions (compose it from the indexer stages)")
    if _same_storage(ref, cap):
        raise ValueError("LAYER's topk_out reference is the captured top-k itself (shares its storage): compose it "
                         "from the indexer stages")
    return T.set_mismatch(ref, cap)


def run_layer(S, fn, tol, steps):
    """``run_check`` for LAYER. With ``meta.compare`` the layer is judged as the task's unittest judges a
    candidate (``layer_compare``): decoder_residual -- LAYER's first two rank-0 outputs, in the layer's
    return order, against the captured output, one case per step; carried -- ``run_layer_carried``.
    U3: with ``meta.compare.topk_out`` (the layer returns its own top-k for the next layers' prev_topk_indices)
    LAYER's rank-0 ``topk_out`` item is judged too (``layer_topk_out``): a bad row fails the step with the UT's
    ``err = max(branch/residual err, 1 + bad_rows / rows)``; a missing / None / copied reference is an error."""
    cmp = S.meta.get("compare") or {}
    tk = cmp.get("topk_out") if isinstance(cmp.get("topk_out"), dict) and cmp.get("topk_out") else None
    if tk and cmp.get("form") != "decoder_residual":
        return {"cases": 0, "max_err": 0.0, "worst": None, "failures": [], "tie_tokens": 0, "ok": False,
                "errors": [f"meta.compare.topk_out with form {cmp.get('form')!r}: the returned top-k is judged with "
                           "decoder_residual only"]}
    if cmp.get("form") == "carried":
        return run_layer_carried(S, fn, tol, steps, cmp)
    if cmp.get("form") != "decoder_residual":
        return run_check(S, fn, lambda n: {"tol": tol}, steps)
    lc = _layer_compare()
    res = {"cases": 0, "max_err": 0.0, "worst": None, "failures": [], "errors": [], "tie_tokens": 0}
    if tk:
        res["topk_out"] = {"judged": 0, "bad_steps": 0, "first_bad": None}
    for i in steps:
        try:
            items = [g for g in fn(S, i) if g[0] == 0]
            got = items[:2]
            if len(got) < 2:
                raise ValueError("LAYER must return rank 0's (branch, residual) outputs in the layer's order")
            captured = S.step(0, i)["out"]
            err, ties = lc.decoder_err((got[0][2], got[1][2]), (captured[0], captured[1]), native_aux(S, i, cmp),
                                       unit=float(cmp.get("unit", lc.U_BF16)),
                                       tie_rel=float((cmp.get("router") or {}).get("tie_rel") or 0.0))
            n_bad = 0
            if tk:
                n_bad, rows, notes = layer_topk_out(S, i, items)
                res["topk_out"]["judged"] += 1
                if n_bad:
                    res["topk_out"]["bad_steps"] += 1
                    if res["topk_out"]["first_bad"] is None:
                        res["topk_out"]["first_bad"] = dict(notes, step=i, bad_rows=n_bad, rows=rows)
                    base = err if isinstance(err, (int, float)) and math.isfinite(err) else 0.0
                    err = max(base, _topk_out().mismatch_err(n_bad, rows))
        except Exception as exc:
            res["errors"].append(f"step {i}: {type(exc).__name__}: {exc}")
            continue
        res["cases"] += 1
        res["tie_tokens"] += ties
        if err >= res["max_err"]:
            res["max_err"], res["worst"] = err, {"step": i, "rank": 0, "output": "layer (decoder_residual)"}
        if n_bad:   # a bad returned top-k fails at every tol (the UT's verdict is False, not err > tol)
            res["failures"].append({"step": i, "rank": 0, "output": "layer topk_out", "err": err, "bound": tol,
                                    "bad_rows": n_bad})
        elif not (math.isfinite(err) and err <= tol):
            res["failures"].append({"step": i, "rank": 0, "output": "layer", "err": err, "bound": tol})
    res["ok"] = res["cases"] > 0 and not res["failures"] and not res["errors"]
    res["failures"], res["errors"] = res["failures"][:20], res["errors"][:20]
    return res


def _steps(S, limit):
    n = S.n_steps
    return list(range(n if not limit else min(n, limit)))


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------

# vLLM logs the attention backend either as "Using X backend ..." or, when the platform drops incompatible
# ones, as "Found incompatible backend(s) [...]. Overriding with X out of potential backends" (ROCm, T2 Qwen3).
BACKEND_LINE = re.compile(r"Using .*(backend|for attention|Experts|MoE)|moe_backend=|attention_backend=|"
                          r"Overriding with \w+ out of potential backends", re.I)


def _source_file(target):
    """File of a ``pkg.mod:Class.fn`` target, found without importing the framework."""
    mod = str(target or "").split(":")[0]
    if not mod:
        return None
    top, _, rest = mod.partition(".")
    try:
        spec = importlib.util.find_spec(top)
    except (ImportError, ValueError):
        return None
    if not spec or not spec.submodule_search_locations:
        return None
    base = os.path.join(list(spec.submodule_search_locations)[0], *rest.split(".")) if rest else None
    for cand in ([base + ".py", os.path.join(base, "__init__.py")] if base else []):
        if os.path.isfile(cand):
            return cand
    return None


# Packages whose sources a native op may run in (framework, kernel libraries); only the installed ones are listed.
SOURCE_PACKAGES = ("vllm", "sglang", "aiter", "aiter_meta", "triton", "torch", "flashinfer", "flydsl")


def _source_roots(target=None, framework_src=None):
    """Where to look up native sources, so nobody searches the filesystem (``find /`` walks the NFS
    mounts for many minutes): each installed package of SOURCE_PACKAGES plus the target's own top
    package -> {"dir", "csrc" (its C++/HIP sources, when shipped)}, found with find_spec (no import),
    and ``framework_src`` (the framework checkout: the C++/HIP kernels a wheel does not ship, e.g.
    ``csrc/``) when it is a dir."""
    names = list(SOURCE_PACKAGES)
    top = str(target or "").split(":")[0].split(".")[0]
    if top and top not in names:
        names.insert(0, top)
    roots = {}
    for n in names:
        try:
            spec = importlib.util.find_spec(n)
        except (ImportError, ValueError):
            spec = None
        if not spec or not spec.submodule_search_locations:
            continue
        d = list(spec.submodule_search_locations)[0]
        csrc = os.path.join(d, "csrc")
        roots[n] = {"dir": d, "csrc": csrc if os.path.isdir(csrc) else None}
    out = {"packages": roots}
    if framework_src and os.path.isdir(framework_src):
        csrc = os.path.join(framework_src, "csrc")
        out["framework_src"] = {"dir": os.path.abspath(framework_src), "csrc": csrc if os.path.isdir(csrc) else None}
    return out


def _backend_lines(task, limit=12):
    """Kernel/backend choices the framework logged while Freeze captured this layer."""
    log = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(task))), "capture",
                       os.path.basename(os.path.abspath(task)), "server.log")
    if not os.path.isfile(log):
        return {"log": None, "lines": []}
    seen = []
    with open(log, errors="replace") as f:
        for line in f:
            if (BACKEND_LINE.search(line) and "Initializing a V1" not in line
                    and "ViT" not in line and "MMEncoder" not in line):
                msg = re.sub(r"^.*?\] ", "", line.strip())[:300]
                if msg not in seen:
                    seen.append(msg)
                if len(seen) >= limit:
                    break
    return {"log": log, "lines": seen}


def cmd_inspect(task):
    S = Session(task)
    io = S.io(0)
    s0 = io["steps"][0]
    windex = _json(os.path.join(S.task, "layer_weights", "rank0.json"), {}) or {}
    nm = S.meta.get("numerics") or {}
    return {
        "task": S.task, "layer": io.get("layer"), "layer_index": io.get("layer_index"), "tp": S.tp,
        "n_steps": S.n_steps, "target_callable": S.meta.get("target_callable"),
        "source_file": _source_file(S.meta.get("target_callable")),
        "backends": _backend_lines(S.task),
        "source_roots": _source_roots(S.meta.get("target_callable"), os.environ.get("FRAMEWORK_SRC")),
        "regime": {k: (S.meta.get("regime") or {}).get(k) for k in ("kv_cache_dtype", "cuda_graph", "moe_backend", "env")},
        "step0": {"args": describe(s0.get("args")), "kwargs": describe(s0.get("kwargs")), "out": describe(s0.get("out")),
                  "extra": describe(s0.get("extra"))},
        "boundaries": {name: [{"args": describe(c.get("args")), "kwargs": describe(c.get("kwargs")),
                               "out": describe(c.get("out"))} for c in calls]
                       for name, calls in (s0.get("boundaries") or {}).items()},
        "weights": {k: windex.get(k) for k in WEIGHT_KINDS if windex.get(k)},
        "framework_state": io.get("framework"),
        "tol": S.meta.get("tol"),
        "baseline_noise": nm.get("baseline_noise"),
        "negative_controls": {k: v.get("min_failing_err") for k, v in (nm.get("negative_controls") or {}).items()},
        "below_tol_controls": sorted(nm.get("below_tol_controls") or {}),
    }


STAGE_IO_STEPS = 2
DATA_EDGE_ERR = 0.5


def name_edges(stages):
    """{(consumer id, input): (producer id, output)}: the
    nearest earlier output of the same name; failing that, once an earlier stage took the layer input of
    that name, the nearest earlier output whose name contains it (``residual`` -> ``residual1``)."""
    edges, seen, taken = {}, [], set()

    def nearest(match):
        return next(((sid, o) for sid, outs in reversed(seen) for o in outs if match(o)), None)

    for st in stages:
        for inp in st.get("inputs") or []:
            n = inp.get("name")
            prod = nearest(lambda o: o == n)
            if prod is None and n in taken:
                prod = nearest(lambda o: n in o)
            if prod is None:
                taken.add(n)
            else:
                edges[(st["id"], n)] = prod
        seen.append((st["id"], [o.get("name") for o in st.get("outputs") or []]))
    return edges


def _worst_err(got, a_port, b_port, side_b="out"):
    """(max_rel_err, (step, rank)) of input ``a_port`` against ``b_port`` (an output, or with
    ``side_b="in"`` another input) over the (step, rank) both have; None if never comparable."""
    (aid, an), (bid, bn) = a_port, b_port
    worst, at = None, None
    for key, rec in sorted(got.get(aid, {}).items()):
        p = got.get(bid, {}).get(key)
        if p is None or an not in rec["in"] or bn not in p[side_b]:
            continue
        a, b = rec["in"][an], p[side_b][bn]
        if tuple(a.shape) != tuple(b.shape):
            continue
        e = _lib().max_rel_err(a, b)
        if worst is None or not e <= worst:
            worst, at = e, key
    return (worst, at) if worst is not None else None


def _source_of(stages, got, port, before):
    """The earlier stage output whose ref is the data of input ``port`` (the best one within
    ``DATA_EDGE_ERR`` / 10), as ``stage.output``; None if none matches."""
    best = None
    for st in stages[:before]:
        for o in st.get("outputs") or []:
            r = _worst_err(got, port, (st["id"], o.get("name")))
            if r is not None and r[0] <= DATA_EDGE_ERR / 10 and (best is None or r[0] < best[0]):
                best = (r[0], f"{st['id']}.{o.get('name')}")
    return best[1] if best else None


def check_edges(stages, got):
    """Port names are the data flow: along every
    same-name edge a consumer's ``STAGE_IO`` input is its producer's ``ref`` output, and the readers of
    one layer input read the same data. Above ``DATA_EDGE_ERR`` the stage would be tested on other data
    than the layer feeds it; above the producer's tol, a warning. A wrong edge names the earlier output
    that does hold the data, when one does."""
    by_id = {s["id"]: s for s in stages}
    pos = {s["id"]: k for k, s in enumerate(stages)}
    problems, warnings, edges = [], [], []

    def hint(cid, n):
        src = _source_of(stages, got, (cid, n), pos[cid])
        return f"; it holds {src}: name the input after it" if src else ""

    named = name_edges(stages)
    for (cid, n), (pid, o) in sorted(named.items()):
        r = _worst_err(got, (cid, n), (pid, o))
        if r is None:
            continue
        worst, at = r
        try:
            tol = stage_numerics(by_id[pid], o).get("tol")
        except KeyError:
            tol = None
        edges.append({"from": f"{pid}.{o}", "to": f"{cid}.{n}", "max_rel_err": worst, "tol": tol})
        where = f"step {at[0]} rank {at[1]}"
        if not worst <= DATA_EDGE_ERR:
            problems.append(f"data edge {pid}.{o} -> {cid}.{n}: STAGE_IO[{cid!r}] input {n!r} is not "
                            f"STAGE_IO[{pid!r}]'s ref output {o!r} (max_rel_err {worst:.3g}, {where}): the stage "
                            f"would be tested on other data than the layer feeds it (an op applied twice or "
                            f"skipped between the cut points?){hint(cid, n)}")
        elif tol is not None and worst > float(tol):
            warnings.append(f"data edge {pid}.{o} -> {cid}.{n}: max_rel_err {worst:.3g} above {pid}'s tol {tol} "
                            f"({where})")
    first_reader = {}
    for st in stages:
        for inp in st.get("inputs") or []:
            n = inp.get("name")
            if (st["id"], n) in named:
                continue
            if n not in first_reader:
                first_reader[n] = st["id"]
                continue
            r = _worst_err(got, (st["id"], n), (first_reader[n], n), side_b="in")
            if r is not None and not r[0] <= DATA_EDGE_ERR:
                problems.append(f"layer input {n!r}: {first_reader[n]}.{n} and {st['id']}.{n} have the same name but "
                                f"other data (max_rel_err {r[0]:.3g}, step {r[1][0]} rank {r[1][1]}){hint(st['id'], n)}")
    return problems, warnings, edges


KV_WRITE_FMTS = ("bf16", "fp16", "fp8_e4m3fnuz", "fp8_e4m3")
KV_STRIDE_KEYS = ("page", "head", "pos", "v_offset")
V_STRIDE_KEYS = ("page", "head", "pos")


KV_X_KEYS = ("x", "x_stride", "v_pos", "v_dim")


def kv_write_layout(kv_write):
    """The validated ``stages.json`` ``kv_write.layout`` of a stage that writes the current token into
    the KV cache: ``{kv_strides {page, head, pos, v_offset} (cache elements), kv_fmt, kv_heads, qk, v,
    block_size}``; raises ValueError naming what is wrong. ``kv_write.numerics`` needs a ``tol``.
    ``kv_strides`` may add ``{x, x_stride, v_pos, v_dim}`` for an x-packed K (vLLM's paged-attention
    layout, the ROCM_ATTN table; the decode_attention template's ``KV_X``): ``kv_elem_offsets``."""
    lay = (kv_write or {}).get("layout")
    if not isinstance(lay, dict):
        raise ValueError("kv_write needs a layout {kv_strides, kv_fmt, kv_heads, qk, v, block_size}")
    st = lay.get("kv_strides")
    keys = sorted(st) if isinstance(st, dict) else None
    if keys not in (sorted(KV_STRIDE_KEYS), sorted(KV_STRIDE_KEYS + KV_X_KEYS)) or not all(
            isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in st.values()):
        raise ValueError(f"kv_write.layout.kv_strides {st!r} is not {{page, head, pos, v_offset}} of ints "
                         f"(optionally with {{x, x_stride, v_pos, v_dim}} for an x-packed K)")
    if "x" in st and (st["x"] < 1 or st["x_stride"] < 1 or st["v_dim"] < 1
                      or not isinstance(lay.get("qk"), int) or lay["qk"] % st["x"]):
        raise ValueError(f"kv_write.layout.kv_strides {st!r}: an x-packed K needs x >= 1 dividing qk "
                         f"({lay.get('qk')!r}) and positive x_stride, v_dim")
    # optional: V in a buffer of its own (SGLang's token pool), {page, head, pos} of that buffer; K's
    # v_offset is then 0 and the stage handle exposes both buffers (kv_buffers)
    vst = lay.get("v_strides")
    if vst is not None and (not isinstance(vst, dict) or sorted(vst) != sorted(V_STRIDE_KEYS) or not all(
            isinstance(vst[k], int) and not isinstance(vst[k], bool) and vst[k] >= 0 for k in V_STRIDE_KEYS)
            or st["v_offset"] != 0 or "x" in st or int(lay.get("v") or 0) < 1):
        raise ValueError(f"kv_write.layout.v_strides {vst!r} is not {{page, head, pos}} of ints with "
                         "kv_strides.v_offset 0 (no x-packed K) and v >= 1")
    if lay.get("kv_fmt") not in KV_WRITE_FMTS:
        raise ValueError(f"kv_write.layout.kv_fmt {lay.get('kv_fmt')!r} is not one of {list(KV_WRITE_FMTS)}")
    for k in ("kv_heads", "qk", "v", "block_size"):
        # v 0: no separate V row -- a latent cache (MLA) whose current-token row is K = latent | rope only
        lo = 0 if k == "v" else 1
        if not isinstance(lay.get(k), int) or isinstance(lay.get(k), bool) or lay[k] < lo:
            raise ValueError(f"kv_write.layout.{k} {lay.get(k)!r} is not an int >= {lo}")
    num = (kv_write or {}).get("numerics")
    if not isinstance(num, dict) or not isinstance(num.get("tol"), (int, float)):
        raise ValueError("kv_write needs numerics with a tol (the written K / V against STAGE_IO kv_ref)")
    return dict(lay)


def kv_elem_offsets(lay, head, pos, which):
    """Element offsets, from the page's base, of token ``pos`` (in its block), kv ``head``: K's ``qk``
    elements (``which="k"``) or V's ``v``. Plain layout: K at ``head*head + pos*pos + j``, V at
    ``v_offset`` past it. x-packed (``kv_strides.x``): K dim j at ``head*head + pos*pos + (j // x) *
    x_stride + j % x``, V dim j at ``head*head + v_offset + pos*v_pos + j*v_dim`` (as the
    decode_attention template addresses it)."""
    st = lay["kv_strides"]
    base = head * st["head"]
    if not st.get("x"):
        o = base + pos * st["pos"] + (st["v_offset"] if which == "v" else 0)
        return list(range(o, o + (lay["qk"] if which == "k" else lay["v"])))
    x = st["x"]
    if which == "k":
        return [base + pos * st["pos"] + (j // x) * st["x_stride"] + j % x for j in range(lay["qk"])]
    return [base + st["v_offset"] + pos * st["v_pos"] + j * st["v_dim"] for j in range(lay["v"])]


def per_cache_caches(extra):
    """The registry names of a step's KV caches when the layer is replayed per cache (``cases_vllm.per_cache_mode``:
    several caches -- ``extra["kv_caches"]`` -- or one registered by its prefix), else []."""
    ex = extra or {}
    ents = ex.get("kv_caches")
    if isinstance(ents, list):
        return [e.get("key") for e in ents if isinstance(e, dict) and e.get("status") != "no_cache"]
    if ex.get("registered_by_prefix") is True:
        return [ex.get("layer_name")]
    return []


def kv_write_problems(st, io, S, i, X, r, torch):
    """What is wrong with a ``kv_write`` stage's declaration and its ``STAGE_IO`` ``kv_ref`` at step i."""
    kw = st.get("kv_write")
    if not kw:
        return []
    try:
        lay = kv_write_layout(kw)
    except ValueError as e:
        return [str(e)]
    out = []
    per_cache = per_cache_caches(S.extra(r, i)) if S is not None else []
    if per_cache:
        out.append(f"kv_write on a layer replayed per KV cache ({per_cache}): the stage harness checks one cache "
                   "through one layout and refuses it (stage_cases); declare kv_write_skip with the reason")
    if not io.get("kv"):
        out.append("kv_write on a stage whose STAGE_IO has no kv: True (it never sees the cache)")
    if not callable(io.get("kv_ref")):
        return out + ["kv_write needs STAGE_IO kv_ref(S, i, X, r) -> (K [rows, kv_heads, qk], V [rows, kv_heads, v])"]
    with torch.no_grad():
        kvr = io["kv_ref"](S, i, X, r)
    if isinstance(kvr, (tuple, list)) and len(kvr) == 2:
        k, v = kvr
    elif isinstance(kvr, dict):
        k, v = kvr.get("k"), kvr.get("v")
    else:
        return out + [f"kv_ref returned {type(kvr).__name__}, not (K, V)"]
    if lay["v"] == 0 and v is None:
        # a latent cache: K only
        v = torch.zeros(tuple(k.shape[:2]) + (0,), dtype=torch.float64) if torch.is_tensor(k) else None
    for name, t, d in (("K", k, lay["qk"]), ("V", v, lay["v"])):
        if not (torch.is_tensor(t) and t.dtype == torch.float64 and t.dim() == 3
                and tuple(t.shape[1:]) == (lay["kv_heads"], d) and bool(torch.isfinite(t).all())):
            out.append(f"kv_ref {name} must be a finite float64 [rows, {lay['kv_heads']}, {d}] tensor, got "
                       f"{getattr(t, 'dtype', type(t).__name__)} {tuple(getattr(t, 'shape', ()))}")
    if not out and k.shape[0] != v.shape[0]:
        out.append(f"kv_ref K has {k.shape[0]} rows, V {v.shape[0]}")
    return out


INPUTS_ONLY_FIX = ("the reference uses a value that is not one of its declared inputs: declare it as an input in "
                   "stages.json (and return it from STAGE_IO inputs), or change the reference to compute from its "
                   "inputs, the weights and the step's extra only")


def inputs_only_problem(st, io, sealed, i, X, r, torch):
    """Why stage ``st``'s ``ref`` (and ``kv_ref`` of a ``kv_write`` stage) cannot run on its declared inputs alone, or
    None. ``sealed``: a :class:`ProbeSession` view of the check's Session; ``X`` the inputs ``STAGE_IO inputs`` gave
    for captured step ``i``. The reference is called once more, as ``stage_probe.py`` calls it on a layer kernel's
    probed ports (route=direct gate): with the same inputs and weights and the step's ``extra``, at a probe call's
    step index, where the captured step's args / kwargs / out are absent and reading a captured boundary raises. A
    reference that reads anything else of the capture passes every check on captured data and fails the direct gate
    with category contract; here it fails check-refs."""
    key = sealed.add_captured(i)
    for name in ("ref", "kv_ref") if st.get("kv_write") else ("ref",):
        if not callable(io.get(name)):
            continue
        try:
            with torch.no_grad():
                io[name](sealed, key, X, r)
        except Exception as exc:  # the agent's code
            return (f"{name} runs on the captured step but not on its declared inputs alone (what stage_probe gives "
                    f"it on probed data: no captured boundary, args, kwargs or out): {type(exc).__name__}: {exc} -- "
                    f"{INPUTS_ONLY_FIX}")
    return None


def check_stage_io(S, stages, stage_io, steps):
    """``STAGE_IO`` (stage_cases.py) on the CPU: every stage has one; on the first steps and every rank its
    ``inputs`` are tensors named in stages.json and its ``ref`` returns one finite float64 tensor per
    output, also when it is given nothing of the capture but those inputs, the weights and the step's extra
    (``inputs_only_problem``: the rule stage_probe.py applies on probed data); along every same-name data edge
    the consumer's input is the producer's ref output (``check_edges``). The native side is the stage smoke's
    (GPU) to check."""
    torch = _torch()
    problems, per, got = [], {}, {}
    if not isinstance(stage_io, dict):
        return {"problems": ["ref_stages.py defines no STAGE_IO (the stage task dirs are built from it)"], "stages": {},
                "warnings": [], "edges": []}
    # the probe's rule (ProbeSession), here on the captured steps: see inputs_only_problem
    sealed = ProbeSession.view(S) if isinstance(S, Session) else None
    for st in stages:
        sid = st["id"]
        io = stage_io.get(sid)
        if not isinstance(io, dict) or not all(callable(io.get(k)) for k in ("inputs", "ref", "native")):
            problems.append(f"STAGE_IO[{sid!r}]: needs callable inputs / ref / native")
            continue
        declared = {i.get("name") for i in st.get("inputs") or []}
        n_out = len(st.get("outputs") or [])
        ranks = S.ranks if int(st.get("tp") or 1) > 1 else None
        bad = []
        for i in steps:
            try:
                X = {r: dict(io["inputs"](S, i, r)) for r in S.ranks}
                for r, x in X.items():
                    extra = sorted(k for k in x if k not in declared)
                    if extra:
                        bad.append(f"step {i} rank {r}: inputs {extra} are not stages.json inputs of {sid}")
                    if not all(torch.is_tensor(v) for v in x.values()):
                        bad.append(f"step {i} rank {r}: a non-tensor input")
                    with torch.no_grad():
                        out = io["ref"](S, i, X if ranks else {r: x}, r)
                    out = list(out) if isinstance(out, (tuple, list)) else [out]
                    if len(out) != n_out:
                        bad.append(f"step {i} rank {r}: ref returned {len(out)} outputs, stages.json lists {n_out}")
                    elif not all(torch.is_tensor(t) and t.dtype == torch.float64 and bool(torch.isfinite(t).all())
                                 for t in out):
                        bad.append(f"step {i} rank {r}: ref outputs must be finite float64 tensors")
                    else:
                        got.setdefault(sid, {})[(i, r)] = {
                            "in": x, "out": dict(zip((o.get("name") for o in st.get("outputs") or []), out))}
                    bad += kv_write_problems(st, io, S, i, X if ranks else {r: x}, r, torch)
                    if sealed is not None and not bad:
                        why = inputs_only_problem(st, io, sealed, i, X if ranks else {r: x}, r, torch)
                        if why:
                            bad.append(f"step {i} rank {r}: {why}")
            except Exception as exc:  # the agent's code
                bad.append(f"step {i}: {type(exc).__name__}: {exc}")
            if bad:
                break
        per[sid] = {"ok": not bad, "problems": bad[:3]}
        problems += [f"STAGE_IO[{sid!r}] {b}" for b in bad[:3]]
    edge_problems, warnings, edges = check_edges(stages, got)
    return {"problems": problems + edge_problems, "stages": per, "warnings": warnings, "edges": edges}


# ---------------------------------------------------------------------------
# all-reduce rounding evidence (W4.3): a record, never part of a verdict or a tol
# ---------------------------------------------------------------------------

AR_ROUNDS = ("rne", "trunc")
AR_MIN_DISCORDANT, AR_SIGMAS = 100, 5.0
AR_BIAS_NEAR, AR_BIAS_FAR, AR_BIAS_SPREAD = 0.125, 0.375, 0.0625
# the spread test needs both mantissa halves populated and apart: a relative bias implying >= AR_BIAS_FAR ulp
# overall gives a spread of AR_BIAS_FAR * (mean hi - mean lo mantissa) / mean mantissa, which must clear
# AR_BIAS_SPREAD with a 1.5x margin
AR_BIAS_MIN_HALF = 100
AR_BIAS_MANT_SEP = 1.5 * AR_BIAS_SPREAD / AR_BIAS_FAR
AR_RULE = ("the captured all-reduce output against the reference's ONE unrounded sum (ref_stage_lib AR_TAP), per "
           "element: equal to trunc(sum) only (n_trunc), to rne(sum) only (n_rne), both, neither; identical captures "
           "of one step (the ranks of the all-reduce) and the same output seen by a later check count once; "
           f"decisive only when n_rne + n_trunc >= {AR_MIN_DISCORDANT} and |n_rne - n_trunc| >= "
           f"{AR_SIGMAS:g} * sqrt(n_rne + n_trunc) (a sign test on the discordant elements), else inconclusive; "
           "trunc(x) is rne(x - 0.5 ulp) bit for bit, so a reference biased in magnitude fools the sign test: with m = "
           "the mean over the elements of sign(sum) * (captured - sum) / ulp (output ulps at the captured value's "
           "exponent, the direction from the capture's sign; sums exactly representable in bf16, ties, zeros, "
           "non-finite and, where the reference's all-reduce records its partials' magnitudes (ref_stage_lib "
           "AR_SCALE), sums coarse at the output ulp -- cancelling below their largest partial's binade, or with the "
           "smallest partial's ulp at least half the output ulp -- left out) the implied reference "
           "bias is -m under rne and -m - 0.5 under trunc, and the sign test's rounding is decided only when its "
           f"implied bias is within {AR_BIAS_NEAR:g} ulp of zero, the other's at least {AR_BIAS_FAR:g} ulp away and "
           "the implied bias over the captured values with mantissa in [1, 1.5) and in [1.5, 2) differs by at most "
           f"{AR_BIAS_SPREAD:g} ulp (a relative bias of the reference grows with the mantissa), else inconclusive "
           f"(bias-confounded); with fewer than {AR_BIAS_MIN_HALF} elements in either half or their mean "
           f"mantissas closer than {AR_BIAS_MANT_SEP:g} of the overall mean (the spread test then has no power) "
           "inconclusive (no-bias-estimate); a bias constant in output ulps near 0.5 ulp stays indistinguishable "
           "from the other rounding")


def ar_stage_ids(stages):
    """Stages with a TP all-reduce whose rounding stages.json states: ``tp`` > 1 and ``allreduce.round``."""
    out = []
    for st in stage_list(stages):
        ar = st.get("allreduce")
        try:
            tp = int(st.get("tp") or 1)
        except (TypeError, ValueError):
            tp = 1
        if isinstance(ar, dict) and "round" in ar and tp > 1 and not st.get("replaced_by") and st.get("id"):
            out.append(st["id"])
    return out


def ar_decision(n_rne, n_trunc):
    """``"rne"`` / ``"trunc"`` when the discordant elements decide (:data:`AR_RULE`), else ``"inconclusive"``."""
    d = int(n_rne) + int(n_trunc)
    if d >= AR_MIN_DISCORDANT and abs(int(n_rne) - int(n_trunc)) >= AR_SIGMAS * math.sqrt(d):
        return "rne" if n_rne > n_trunc else "trunc"
    return "inconclusive"


def ar_implied_bias(bias_sum, bias_n):
    """``{"rne": -m, "trunc": -m - 0.5}`` (output ulps, magnitude direction; m = ``bias_sum / bias_n``, the mean
    signed deviation of the capture from the reference sum, :func:`ref_stage_lib.ar_round_agreement`): the bias of
    the reference sum each rounding implies; None without any element."""
    try:
        n = int(bias_n or 0)
        m = float(bias_sum) / n if n > 0 else None
    except (TypeError, ValueError):
        m = None
    if m is None or not math.isfinite(m):
        return None
    return {"rne": -m, "trunc": -m - 0.5}


def ar_decide(n_rne, n_trunc, bias_sum=None, bias_n=None, *, lo=None, hi=None):
    """The evidence decision (:data:`AR_RULE`): ``{"decision", "sign_test", "implied_bias", "implied_bias_lo",
    "implied_bias_hi", "bias_spread", "mant_sep", "decision_reason"}``. ``sign_test`` is :func:`ar_decision`; it
    stands only when the bias its rounding implies is near zero (``<= AR_BIAS_NEAR``), the other rounding's is not
    (``>= AR_BIAS_FAR``) and the implied bias of the lower and upper mantissa halves (``lo`` / ``hi``:
    ``(bias_sum, bias_n, mant_sum)`` each) differs by at most ``AR_BIAS_SPREAD``: otherwise a reference biased in
    magnitude could produce it (trunc(x) == rne(x - 0.5 ulp)) and the decision is ``inconclusive``
    (``bias-confounded``). ``no-bias-estimate`` (inconclusive) when no element gives the bias, or a half has fewer
    than ``AR_BIAS_MIN_HALF`` elements, or no mantissa sum, or ``mant_sep`` (the halves' mean mantissas apart,
    relative to the overall mean) is below ``AR_BIAS_MANT_SEP``: the spread test cannot see a relative bias then."""
    sign = ar_decision(n_rne, n_trunc)
    imp = ar_implied_bias(bias_sum, bias_n)
    halves = [h if isinstance(h, (tuple, list)) and len(h) in (2, 3) else None for h in (lo, hi)]
    ilo, ihi = (ar_implied_bias(*h[:2]) if h else None for h in halves)
    spread = ilo["rne"] - ihi["rne"] if ilo and ihi else None
    out = {"sign_test": sign, "implied_bias": imp, "implied_bias_lo": ilo, "implied_bias_hi": ihi,
           "bias_spread": spread, "mant_sep": _ar_mant_sep(*halves) if ilo and ihi else None}
    if sign not in AR_ROUNDS:
        return dict(out, decision="inconclusive", decision_reason="sign-test")
    if imp is None or spread is None or out["mant_sep"] is None or out["mant_sep"] < AR_BIAS_MANT_SEP \
            or min(int(halves[0][1]), int(halves[1][1])) < AR_BIAS_MIN_HALF:
        return dict(out, decision="inconclusive", decision_reason="no-bias-estimate")
    other = "trunc" if sign == "rne" else "rne"
    if abs(imp[sign]) <= AR_BIAS_NEAR and abs(imp[other]) >= AR_BIAS_FAR and abs(spread) <= AR_BIAS_SPREAD:
        return dict(out, decision=sign, decision_reason="decisive")
    return dict(out, decision="inconclusive", decision_reason="bias-confounded")


def _ar_mant_sep(lo, hi):
    """(mean mantissa of ``hi`` - of ``lo``) / the overall mean mantissa (``(bias_sum, bias_n, mant_sum)`` each);
    None without the mantissa sums."""
    try:
        (_, n_lo, m_lo), (_, n_hi, m_hi) = lo, hi
        n_lo, n_hi, m_lo, m_hi = int(n_lo), int(n_hi), float(m_lo), float(m_hi)
        if n_lo <= 0 or n_hi <= 0:
            return None
        sep = (m_hi / n_hi - m_lo / n_lo) / ((m_lo + m_hi) / (n_lo + n_hi))
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return sep if math.isfinite(sep) else None


def ar_decide_record(r):
    """:func:`ar_decide` of an evidence record (``rne_only``, ``trunc_only``, ``bias_*``)."""
    return ar_decide(r.get("rne_only", 0), r.get("trunc_only", 0), r.get("bias_sum"), r.get("bias_n"),
                     lo=(r.get("bias_lo_sum"), r.get("bias_lo_n"), r.get("bias_lo_mant_sum")),
                     hi=(r.get("bias_hi_sum"), r.get("bias_hi_n"), r.get("bias_hi_mant_sum")))


def _content_key(t):
    """``(dtype, shape, sha256 of the bytes)`` of a captured tensor: the dedup key of :class:`ArEvidence` (the ranks
    of one all-reduce capture the same bytes). numpy when torch can hand the bytes over, else torch alone
    (``torch.save`` of a byte copy), so an image without a working numpy bridge still dedups by content."""
    torch = _torch()
    b = t.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    try:
        raw = b.numpy().tobytes()
    except Exception:  # noqa: BLE001  (no numpy bridge)
        import io
        buf = io.BytesIO()
        torch.save(b.clone(), buf)
        raw = b"torch.save:" + buf.getvalue()
    return str(t.dtype), tuple(t.shape), hashlib.sha256(raw).hexdigest()


class ArEvidence:
    """Collects :func:`ref_stage_lib.ar_round_agreement` per all-reduce stage over the compared cases whose ``ref``
    is a bound all-reduce output (it carries ``AR_TAP``): ``observer(check)`` is a ``run_check`` ``observe``."""

    def __init__(self):
        self.per, self._seen, self.errors = {}, set(), 0

    def observer(self, check):
        return lambda i, rank, name, captured, ref, num, ok, err: self.add(check, i, rank, name, captured, ref)

    def add(self, check, i, rank, name, captured, ref):
        """Never raises (a record must not fail a check or a candidate): a case the evidence code cannot read is
        counted in the stage's ``errors`` (``self.errors`` when not even the stage is known) and left out."""
        sid = None
        try:
            tap = getattr(ref, _lib().AR_TAP, None)
            if not tap:
                return
            sid, total = tap
            rec = self.per.setdefault(sid, {"cases": 0, "elements": 0, "both": 0, "trunc_only": 0, "rne_only": 0,
                                            "neither": 0, "dup_cases": 0, "not_bf16": 0, "errors": 0, "checks": [],
                                            "bias_n": 0, "bias_sum": 0.0, "bias_coarse": 0,
                                            "bias_lo_n": 0, "bias_lo_sum": 0.0, "bias_lo_mant_sum": 0.0,
                                            "bias_hi_n": 0, "bias_hi_sum": 0.0, "bias_hi_mant_sum": 0.0})
            key = (sid, i, name, _content_key(captured))
            if key in self._seen:
                rec["dup_cases"] += 1
                return
            a = _lib().ar_round_agreement(captured, total)
            self._seen.add(key)
            if a is None:
                rec["not_bf16"] += 1
                return
            rec["cases"] += 1
            for k, v in a.items():
                rec[k] += v
            if check not in rec["checks"]:
                rec["checks"].append(check)
        except Exception:  # noqa: BLE001
            if sid in self.per:
                self.per[sid]["errors"] = self.per[sid].get("errors", 0) + 1
            else:
                self.errors += 1

    def record(self, stages=None):
        """``{sid: counts + discordant + decision}`` (+ ``current`` / ``differs`` from ``stages``): every stage of
        :func:`ar_stage_ids` (no tapped case: ``decision: "no_evidence"``) and every tapped one."""
        by_id = {s.get("id"): s for s in stage_list(stages)} if stages is not None else {}
        out = {}
        for sid in list(ar_stage_ids(stages) if stages is not None else []) + [s for s in self.per]:
            if sid in out:
                continue
            r = dict(self.per.get(sid) or {"cases": 0})
            if r["cases"]:
                r["discordant"] = r["rne_only"] + r["trunc_only"]
                r.update(ar_decide_record(r))
            else:
                r["decision"] = "no_evidence"
            if sid in by_id:
                cur = (by_id[sid].get("allreduce") or {}).get("round") \
                    if isinstance(by_id[sid].get("allreduce"), dict) else None
                r["current"] = cur
                r["differs"] = r["decision"] in AR_ROUNDS and r["decision"] != cur
            out[sid] = r
        return out


def _ar_fitted(st, lit, mode):
    """Did fit-params move stage ``st``'s ``allreduce.round`` from ``lit`` to ``mode`` (``allreduce.fit`` or
    ``template.fit`` ``fields["@allreduce.round"]``)? Then the reference's literal is the pre-fit value, as fit-params
    leaves ref_stages.py alone, and the difference is expected."""
    for holder in (st.get("allreduce"), st.get("template")):
        fit = holder.get("fit") if isinstance(holder, dict) else None
        f = ((fit.get("fields") or {}).get(AR_KEY) if isinstance(fit, dict) else None) or {}
        if isinstance(f, dict) and f.get("from") == lit and f.get("to") == mode:
            return True
    return False


def ar_binding_warnings(notes, stages=None):
    """check-refs warnings from :func:`ref_stage_lib.ar_notes` (records, never problems). A stage whose
    stages.json records the move from the literal to its value (fit-params' ``allreduce.fit`` / ``template.fit``,
    :func:`_ar_fitted`) gets none."""
    by_id = {s.get("id"): s for s in stage_list(stages)} if stages is not None else {}
    return [f"stage {sid}: ref_stages.py rounds its all-reduce output with the literal {lit!r}, stages.json "
            f"allreduce.round is {mode!r}: the reference used stages.json (ref_stage_lib.round_to of an "
            f"L.allreduce result, W4.3)" for sid, (lit, mode) in sorted(notes.get("literal_differs", {}).items())
            if not (sid in by_id and _ar_fitted(by_id[sid], lit, mode))]


def check_plan(stages, mod):
    """``(plan, problems)``: the contract's CHECKS as check-refs runs them, ``plan`` = ``[(name, stage ids, run,
    numerics_of)]`` in CHECKS order; ``numerics_of(output)`` comes from ``stages`` (a single-stage check: the
    stage's numerics) or the check's own ``numerics``. fit-params builds it once from the original stages.json so
    every candidate is judged at the same tol."""
    by_id = {s["id"]: s for s in stage_list(stages)}
    checks = getattr(mod, "CHECKS", None)
    problems, plan = [], []
    if not isinstance(checks, dict) or not checks:
        problems.append("ref_stages.py defines no CHECKS")
        checks = {}
    for name, c in checks.items():
        ids = list(c.get("stages") or [])
        unknown = [s for s in ids if s not in by_id]
        if not ids or unknown or not callable(c.get("run")):
            problems.append(f"check {name}: needs `stages` (known stage ids; unknown: {unknown}) and a callable `run`")
            continue
        if c.get("numerics"):
            numerics_of = (lambda n, own=c["numerics"]: own.get(n) if isinstance(own.get(n), dict) else own)
        elif len(ids) == 1:
            numerics_of = (lambda n, st=by_id[ids[0]]: stage_numerics(st, n))
        else:
            problems.append(f"check {name}: covers {len(ids)} stages, so it needs its own composed `numerics`")
            continue
        plan.append((name, ids, c["run"], numerics_of))
    return plan, problems


def cmd_check_refs(task, contract, limit=0, *, session=None, write=True):
    """Every reference against the capture; writes ``C/ref_check.json`` (``write``). ``session``: an open
    :class:`Session` of ``task`` to reuse (fit-params: one weight fetch for the whole run)."""
    L = _lib()
    L.reset_template_reads()
    L.reset_ar_notes()
    stages, mod = load_contract(contract)
    S = session if session is not None else Session(task)
    by_id = {s["id"]: s for s in stage_list(stages)}
    plan, problems = check_plan(stages, mod)
    covered, results = set(), {}
    ev = ArEvidence()
    for name, ids, run, numerics_of in plan:
        with L.ar_context(stages, ids):
            r = run_check(S, run, numerics_of, _steps(S, limit), observe=ev.observer(name))
        r["stages"] = ids
        results[name] = r
        if r["ok"]:
            covered.update(ids)
    uncovered = sorted(set(by_id) - covered)
    if uncovered:
        problems.append(f"stages without a passing reference check: {uncovered}")
    layer = None
    derived = ((stages.get("numerics") or {}) if isinstance(stages, dict) else {}).get("layer_derived")
    if not callable(getattr(mod, "LAYER", None)):
        problems.append("ref_stages.py defines no LAYER (the whole layer composed from the stage references)")
    elif not isinstance(derived, (int, float)) or not derived > 0:
        problems.append("stages.json has no numerics.layer_derived (the composed envelope)")
    else:
        with L.ar_context(stages):
            layer = run_layer(S, mod.LAYER, float(derived), _steps(S, limit))
        if not layer["ok"]:
            problems.append(f"LAYER exceeds the derived envelope {derived} or errored")
    failed = sorted(n for n, r in results.items() if not r["ok"])
    if failed:
        problems.append(f"failing checks: {failed}")
    try:
        layer_order = effective_stages(stages)
    except ValueError as e:
        problems.append(f"stages.json: {e}")
        layer_order = stage_list(stages)
    with L.ar_context(stages):
        stage_io = check_stage_io(S, layer_order, getattr(mod, "STAGE_IO", None), _steps(S, limit)[:STAGE_IO_STEPS])
    problems += stage_io["problems"]
    tk, tkw = template_keep_problems(contract)
    problems += tk
    binding, bw = template_binding(contract, stages, L.template_reads())
    bw = bw + ar_binding_warnings(L.ar_notes(), stages) + ar_order_warnings(stages)
    out = {"ok": not problems, "problems": problems, "warnings": stage_io["warnings"] + tkw + bw, "checks": results,
           "layer": layer, "stage_io": stage_io,
           "uncovered": uncovered, "steps": len(_steps(S, limit)), "all_steps": len(_steps(S, limit)) == S.n_steps,
           "ranks": S.tp, "refs_sha": refs_sha(contract), "oracle_fingerprint": oracle_fingerprint(S.task)}
    if binding is not None:
        out["template_binding"] = binding           # a record (fit-params' binding); never a problem
    if ar_stage_ids(stages):
        out["ar_evidence"] = ev.record(stages)       # W4.3: a record (fit-params auto reads it); never ok / tol
    if write:
        _write_json(os.path.join(os.path.abspath(contract), "ref_check.json"), out)
    return out


def calibration(derived, measured, noise, recorded_tol):
    """The tol rule, without I/O. ``margin_proven`` when every control, having failed at the tol it was
    recorded at, therefore fails at ``margin_tol`` too (a case that fails at a tol fails at any lower one)."""
    tol = min(derived, max(MEASURED_X * measured, NOISE_X * noise))
    problems = [] if tol > 0 else [f"layer_tol {tol} is not positive (measured {measured}, noise {noise})"]
    margin_tol = CONTROL_MARGIN * tol
    rule = (f"min(derived, max({MEASURED_X:g}*measured, {NOISE_X:g}*noise)); every control still fails "
            f"at least one check at {CONTROL_MARGIN:g}*layer_tol")
    return {"ok": not problems, "layer_tol": tol, "margin_tol": margin_tol, "problems": problems,
            "margin_proven": isinstance(recorded_tol, (int, float)) and 0 < margin_tol <= recorded_tol,
            "derivation": {"derived": derived, "measured": measured, "noise": noise, "rule": rule}}


def control_problems(numerics, task_control_names):
    """What Freeze recorded about the controls, before any margin can be judged."""
    recorded = numerics.get("negative_controls") or {}
    below = numerics.get("below_tol_controls") or {}
    problems = [f"control {n}: recorded as below_tol (the layer UT cannot see it)" for n in sorted(below)]
    problems += [f"control {n}: in controls/ but not recorded as caught by Freeze"
                 for n in sorted(set(task_control_names) - set(recorded) - set(below))]
    if not recorded:
        problems.append("no negative control recorded by Freeze (meta.numerics.negative_controls)")
    return problems


def margin_verdicts(report, k=3):
    """({control: checks it failed}, {weak control: why + weakest cases}, other errors) of a margin run.
    A control is caught when any check fails it: every candidate runs every check, sequence included,
    so the checks controls.json names (which Freeze enforced at its own tol) are not required here."""
    caught, weak = {}, {}
    for n, t in sorted((report.get("task_controls") or {}).items()):
        if t.get("checks") and not t.get("incomplete"):
            caught[n] = t["checks"]
            continue
        ce = t.get("case_errors") or {}
        errs = sorted((e, f"{s}:{c}") for s, cs in ce.items() if isinstance(cs, dict)
                      for c, e in cs.items() if isinstance(e, (int, float)) and e > 0)
        weak[n] = {"why": t.get("why", ""), "weakest_cases": [{"case": c, "err": e} for e, c in errs[:k]]}
    other = [e for e in report.get("errors") or [] if not str(e).startswith("task control ")]
    return caught, weak, other


# meta.compare forms whose per-case error does not depend on the tol (layer_compare.decoder_err / carried_err:
# the smallest tol the case passes at; it fails iff the error is not finite or exceeds the tol)
TOL_FREE_FORMS = ("decoder_residual", "carried")


def offline_records(meta):
    """The recorded controls when their per-case errors decide them at any tol, else None: under
    ``meta.compare`` form decoder_residual or carried a case's error does not depend on the tol (it fails iff
    the error is not finite or exceeds the tol), and verify_freeze recorded every case's error."""
    recorded = (meta.get("numerics") or {}).get("negative_controls") or {}
    if (meta.get("compare") or {}).get("form") not in TOL_FREE_FORMS or not recorded:
        return None
    if not all(isinstance((r or {}).get("case_errors"), dict) for r in recorded.values()):
        return None
    return recorded


def fresh_tol_at(tol, numerics=None):
    """The tol the unittest judges the ``fresh_sequence`` steps at when the layer tol is ``tol``
    (``cases_vllm.fresh_tol`` of a meta stating ``tol``, with this task's derived bound and an explicit
    ``numerics.fresh_tol`` if it has one); None = the layer tol."""
    import cases_vllm as CV
    n = dict(numerics or {})
    meta = {"tol": tol, "numerics": {"layer_tol": tol, "fresh_tol": n.get("fresh_tol"),
                                     "layer_tol_derivation": n.get("layer_tol_derivation") or {}}}
    return CV.fresh_tol(meta)


def _case_tol(case, tol, fresh):
    """A recorded case's tol: the fresh tol for a ``fresh_sequence`` step (``seq[i]:fresh<t>``)."""
    return fresh if fresh and ":fresh" in str(case) else tol


def control_at(rec, tol, fresh=None):
    """(checks failing at ``tol``, min finite failing error or None, failing cases) of one record.
    ``fresh``: the tol of the fresh-sequence steps at this ``tol`` (``fresh_tol_at``), as the unittest
    judges them; without it every case is judged at ``tol``."""
    failing = {s: [(e, c) for c, e in cs.items() if e > _case_tol(c, tol, fresh)]
               for s, cs in (rec.get("case_errors") or {}).items()}
    for s, cs in (rec.get("nonfinite_cases") or {}).items():
        failing.setdefault(s, []).extend((float("inf"), c) for c in cs)
    failing = {s: v for s, v in failing.items() if v}
    finite = [e for v in failing.values() for e, _ in v if math.isfinite(e)]
    return sorted(failing), (min(finite) if finite else None), failing


def offline_margin(recorded, margin_tol, k=3, fresh=None):
    """``margin_verdicts`` from the recorded per-case errors instead of a GPU run (``fresh``: the
    fresh-step tol at ``margin_tol``, ``fresh_tol_at``)."""
    caught, weak = {}, {}
    for n, rec in sorted(recorded.items()):
        checks, _, _ = control_at(rec, margin_tol, fresh)
        if checks:
            caught[n] = checks
            continue
        errs = sorted(((e, f"{s}:{c}") for s, cs in (rec.get("case_errors") or {}).items()
                       for c, e in cs.items()), reverse=True)
        weak[n] = {"why": f"largest recorded error {errs[0][0]:.4g}" if errs else "no recorded case",
                   "largest_cases": [{"case": c, "err": e} for e, c in errs[:k]]}
    return caught, weak


def offline_rerecord(recorded, tol, fresh=None):
    """The control records at ``tol``, from the per-case errors: ``(records, lost names)``."""
    out, lost = {}, []
    for n, rec in recorded.items():
        checks, mfe, _ = control_at(rec, tol, fresh)
        if not checks:
            lost.append(n)
            continue
        out[n] = dict(rec, checks=checks, min_failing_err=mfe)
    return out, sorted(lost)


def weak_problems(weak, margin_tol):
    return [f"control {n}: no check catches it at {CONTROL_MARGIN:g} x layer_tol = {margin_tol:.4g} "
            f"({w['why']}); strengthen it (a larger perturbation of the same bug) and re-run with "
            "--rerun-controls" for n, w in sorted(weak.items())]


def _verify(task, *args):
    """verify_freeze.py on the task under its GPU lock: (ok, FREEZE_VERIFY line or the failure)."""
    spec = _json(os.path.join(task, "freeze_spec.json"), {}) or {}
    lock = os.environ.get("GPU_LOCK") or spec.get("gpu_lock")
    pool = os.environ.get("GPU_POOL") or spec.get("gpu_pool")
    if not lock or not pool:
        return False, "freeze_spec.json has no gpu_lock / gpu_pool to re-run the controls under"
    env = dict(os.environ)
    env.update({k: str(v) for k, v in (spec.get("env") or {}).items()})
    if (os.environ.get("MK_SYNTH_REF_TIMEOUT") or "").strip():   # the caller's export wins over spec.env (A1)
        env["MK_SYNTH_REF_TIMEOUT"] = os.environ["MK_SYNTH_REF_TIMEOUT"]
    groups = os.environ.get("MK_TP_GROUPS") or spec.get("tp_groups")
    if groups:
        env["MK_TP_GROUPS"] = groups
    env.setdefault("GEAK_GPU_POOL_WAIT", "3600")
    cmd = ["bash", lock, str(pool), sys.executable, os.path.join(HERE, "verify_freeze.py"),
           "--task", ".", "--controls-only", *args]
    r = subprocess.run(cmd, cwd=task, env=env, capture_output=True, text=True)
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("FREEZE_VERIFY:")), None)
    if line is None:
        return False, f"no FREEZE_VERIFY line (exit {r.returncode}): {(r.stdout + r.stderr)[-1500:]}"
    return r.returncode == 0 and "PASS" in line, line


BACKUP_DIR = "_calibrate_backup"
BACKED_UP = ("meta.json", os.path.join("controls", "controls.json"))


def _backup(task):
    """Copy the files calibrate changes into ``task/_calibrate_backup/`` before changing them. A
    calibrate that dies half way (killed, timed out) leaves them there, and the next calibrate puts
    them back first (``_restore_backup``)."""
    d = os.path.join(task, BACKUP_DIR)
    if os.path.isdir(d):
        raise RuntimeError(f"{d} exists: an earlier calibrate did not finish; restore it first")
    _copy_into(task, d)


def _copy_into(task, d):
    """Copy BACKED_UP into a new dir ``d``, which appears complete or not at all."""
    tmp = d + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    for rel in BACKED_UP:
        src = os.path.join(task, rel)
        if os.path.isfile(src):
            os.makedirs(os.path.dirname(os.path.join(tmp, rel)), exist_ok=True)
            shutil.copy2(src, os.path.join(tmp, rel))
    os.makedirs(tmp, exist_ok=True)
    os.replace(tmp, d)


def _restore_backup(task):
    """Put the backed-up files back byte for byte; True if there was a backup."""
    d = os.path.join(task, BACKUP_DIR)
    shutil.rmtree(d + ".tmp", ignore_errors=True)
    if not os.path.isdir(d):
        return False
    for rel in BACKED_UP:
        src = os.path.join(d, rel)
        if os.path.isfile(src):
            dst = os.path.join(task, rel)
            shutil.copy2(src, dst + ".restore")
            os.replace(dst + ".restore", dst)
    shutil.rmtree(d)
    return True


PRE_CONTRACT_DIR = "_pre_contract"
PRE_CONTRACT_TREES = ("controls",)          # kept whole: controls.json and every control's own files
PRE_CONTRACT_MANIFEST = "manifest.json"


def _pre_contract_files(task):
    """meta.json and every file under PRE_CONTRACT_TREES (no __pycache__ / .pyc), relative to ``task``."""
    out = ["meta.json"] if os.path.isfile(os.path.join(task, "meta.json")) else []
    for tree in PRE_CONTRACT_TREES:
        for root, dirs, files in os.walk(os.path.join(task, tree)):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            out += [os.path.relpath(os.path.join(root, f), task) for f in sorted(files)
                    if not f.endswith(".pyc") and os.path.isfile(os.path.join(root, f))]  # no dangling link / fifo
    return out


def _save_pre_contract(task):
    """The frozen task as the Contract found it, kept once so ``freeze_layer.py collect --fresh-contract``
    can start a later Contract from it: meta.json and the whole controls/ tree (controls.json and each
    control's mk_adapter.py, which an architect may strengthen), listed in ``manifest.json``. Every
    contract_stage command that takes --task calls this before it does anything (``draft`` / ``inspect``
    run before an architect can edit a control), and calibrate --write again. Not kept for a task that is
    already calibrated (its meta is not the frozen one), nor while an interrupted calibrate's backup is
    there (meta may be its margin run's: the next calibrate restores the backup and keeps the snapshot
    at --write). A copy that fails (unreadable file) leaves no partial dir and only warns: the Contract
    goes on, a later command tries again. Returns True when it wrote the dir."""
    d = os.path.join(task, PRE_CONTRACT_DIR)
    calibrated = "layer_tol" in ((_json(os.path.join(task, "meta.json"), {}) or {}).get("numerics") or {})
    if (os.path.isdir(d) or calibrated or not os.path.isfile(os.path.join(task, "meta.json"))
            or os.path.isdir(os.path.join(task, BACKUP_DIR))):
        return False
    tmp = d + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        files = _pre_contract_files(task)
        for rel in files:
            os.makedirs(os.path.dirname(os.path.join(tmp, rel)), exist_ok=True)
            shutil.copy2(os.path.join(task, rel), os.path.join(tmp, rel))
        os.makedirs(tmp, exist_ok=True)
        _write_json(os.path.join(tmp, PRE_CONTRACT_MANIFEST), {"files": files, "trees": list(PRE_CONTRACT_TREES)})
        os.replace(tmp, d)
    except OSError as e:
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"[contract_stage] WARNING could not keep {PRE_CONTRACT_DIR}/: {e}", file=sys.stderr)
        return False
    return True


def _drop_backup(task):
    shutil.rmtree(os.path.join(task, BACKUP_DIR), ignore_errors=True)


def _margin_run(task, margin_tol, out):
    """Run the task controls with ``meta.tol = margin_tol``, through the harness's own pass test.
    The old control records leave meta for the run (they describe another tol, and verify_freeze
    refuses a record below its tol); meta.json is restored byte for byte."""
    path = os.path.join(task, "meta.json")
    meta = _json(path, {}) or {}
    meta["tol"] = margin_tol
    for k in RECORDED_CONTROLS:
        (meta.get("numerics") or {}).pop(k, None)
    _backup(task)
    try:
        _write_json(path, meta)
        ok, line = _verify(task, "--controls", "", "--out", out)
    finally:
        _restore_backup(task)
    return ok, line, _json(out, {}) or {}


def _sync_control_checks(task, recorded):
    """After the re-record at the calibrated tol: a control whose ``checks`` (named at Freeze's tol)
    no longer all fail keeps the ones that still do, or else takes the checks that caught it, so a
    plain verify_freeze at the new tol agrees with the record. The Freeze names stay in
    ``checks_at_freeze``. Returns ``{name: {"from": [...], "to": [...]}}``."""
    path = os.path.join(task, "controls", "controls.json")
    specs = _json(path, None)
    if not isinstance(specs, dict):
        return {}
    changed = {}
    for name, spec in specs.items():
        seen = list(((recorded.get(name) or {}).get("checks")) or [])
        declared = list((spec or {}).get("checks") or [])
        if not seen or not declared or set(declared) <= set(seen):
            continue
        new = [s for s in declared if s in seen] or seen
        spec.setdefault("checks_at_freeze", declared)
        spec["checks"] = new
        changed[name] = {"from": declared, "to": new}
    if changed:
        _write_json(path, specs)
    return changed


LOCK_FILE = "_calibrate.lock"


def _lock(task):
    """Exclusive flock on ``task/_calibrate.lock`` for one calibrate's whole run (the kernel drops it
    when the process dies). Returns ``(fd, None)``, or ``(None, holder_pid)`` if another calibrate holds it."""
    fd = os.open(os.path.join(task, LOCK_FILE), os.O_RDWR | os.O_CREAT, 0o664)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        holder = os.read(fd, 32).decode(errors="replace").strip() or "?"
        os.close(fd)
        return None, holder
    os.ftruncate(fd, 0)
    os.write(fd, str(os.getpid()).encode())
    return fd, None


def cmd_calibrate(task, contract, **kw):
    """One calibrate per task at a time: a second one would take the first's backup for an interrupted
    one and restore it under it. It fails at once and writes nothing, not even calibration.json."""
    fd, holder = _lock(os.path.abspath(task))
    if fd is None:
        return {"ok": False, "busy": True, "problems": [
            f"another calibrate (pid {holder}) is running on {os.path.abspath(task)}: wait for its "
            "CONTRACT_CALIBRATE line and read its calibration.json; do not start a second one"]}
    try:
        return _calibrate(task, contract, **kw)
    finally:
        os.close(fd)


def _calibrate(task, contract, *, noise=None, write=False, rerun=False, limit=0):
    recovered = _restore_backup(os.path.abspath(task))
    stages, mod = load_contract(contract)
    S = Session(task)
    derived = ((stages.get("numerics") or {}) if isinstance(stages, dict) else {}).get("layer_derived")
    problems = []
    if not callable(getattr(mod, "LAYER", None)):
        problems.append("ref_stages.py defines no LAYER")
    if not isinstance(derived, (int, float)) or not derived > 0:
        problems.append("stages.json has no numerics.layer_derived")
    nm = S.meta.get("numerics") or {}
    noise_from = "--noise"
    if noise is None:
        noise, noise_from = _recorded_noise(S.task, nm)
    if not isinstance(noise, (int, float)):
        problems.append("no BASELINE_NOISE: neither meta.numerics.baseline_noise nor the Freeze verify report "
                        "has it (re-run the Freeze smoke), and no --noise was given")
    if problems:
        out = {"ok": False, "problems": problems}
        _write_json(os.path.join(os.path.abspath(contract), "calibration.json"), out)
        return out
    with _lib().ar_context(stages):
        layer = run_layer(S, mod.LAYER, float("inf"), _steps(S, limit))
    if layer["errors"] or not layer["cases"]:
        out = {"ok": False, "problems": ["LAYER failed to run"] + layer["errors"], "layer": layer}
        _write_json(os.path.join(os.path.abspath(contract), "calibration.json"), out)
        return out
    old_tol = S.meta.get("tol")
    cal = calibration(float(derived), layer["max_err"], float(noise), old_tol)
    cal["derivation"]["noise_from"] = noise_from
    cal.update(measured_worst=layer["worst"], cases=layer["cases"], recorded_at_tol=old_tol, written=False,
               weak_controls={}, recovered_interrupted_calibrate=recovered,
               all_steps=len(_steps(S, limit)) == S.n_steps)
    cal["problems"] += control_problems(nm, _task_control_names(S.task))
    out_path = os.path.join(os.path.abspath(contract), "calibration.json")
    if cal["problems"]:
        cal["ok"] = False
        _write_json(out_path, cal)
        return cal
    offline = None if rerun else offline_records(S.meta)
    cal["refs_sha"] = refs_sha(contract)
    if cal["margin_proven"]:
        cal["margin"] = f"proven by Freeze: every control failed at tol {old_tol} >= {cal['margin_tol']:.4g}"
    elif offline is not None:
        fnum = dict(nm, layer_tol_derivation=cal["derivation"])
        caught, weak = offline_margin(offline, cal["margin_tol"], fresh=fresh_tol_at(cal["margin_tol"], fnum))
        cal.update(margin=f"offline: the per-case errors Freeze recorded ({(S.meta.get('compare') or {}).get('form') or 'decoder_residual'}: independent "
                          "of the tol)",
                   caught_at_margin=caught, weak_controls=weak)
        cal["problems"] += weak_problems(weak, cal["margin_tol"])
        cal["ok"] = not cal["problems"]
    elif not rerun:
        cal["ok"] = False
        cal["problems"].append(f"{CONTROL_MARGIN:g} x layer_tol = {cal['margin_tol']:.4g} is above the tol {old_tol} "
                               "the controls were recorded at: run them there with --rerun-controls")
    else:
        report = os.path.join(os.path.abspath(contract), "controls_at_margin.json")
        ok, line, rep = _margin_run(S.task, cal["margin_tol"], report)
        caught, weak, other = margin_verdicts(rep)
        cal.update(margin=line, margin_report=report, caught_at_margin=caught, weak_controls=weak)
        if not rep.get("task_controls"):
            other = other or [line]
        cal["problems"] += weak_problems(weak, cal["margin_tol"]) + [f"margin run: {e}" for e in other]
        cal["ok"] = not cal["problems"]
    if write and cal["ok"]:
        _save_pre_contract(S.task)
        _backup(S.task)
        try:
            _apply(S.task, cal)
            cal["written"] = True
            if rerun:
                # Re-record at the new tol, under the margin's rule (any check), so meta's control
                # records and controls.json's checks describe the tol meta states. Drop the stale
                # Freeze-tol records first: they describe the old tol and verify_freeze's static check
                # refuses a record below the new (looser) tol, so it would never reach the GPU record
                # (same reason _margin_run strips them). The pre-_apply _backup restores them on failure.
                _mpath = os.path.join(S.task, "meta.json")
                _meta = _json(_mpath, {}) or {}
                for _k in RECORDED_CONTROLS:
                    (_meta.get("numerics") or {}).pop(_k, None)
                _write_json(_mpath, _meta)
                ok, line = _verify(S.task, "--record", "--any-check")
                after = ((_json(os.path.join(S.task, "meta.json"), {}) or {}).get("numerics") or {}).get(
                    "negative_controls") or {}
                lost = sorted(set(nm.get("negative_controls") or {}) - set(after))
                problems = ([f"controls re-record: {line}"] if not ok else []) + [
                    f"control {n}: no longer recorded after the re-record (removed, or not caught)" for n in lost]
                cal.update(rerecord=line, problems=problems, ok=not problems,
                           controls_before={n: (c or {}).get("min_failing_err")
                                            for n, c in (nm.get("negative_controls") or {}).items()},
                           controls_after={n: (c or {}).get("min_failing_err") for n, c in after.items()})
                if not problems:
                    cal["checks_changed"] = _sync_control_checks(S.task, after)
            elif offline is not None:
                after, lost = offline_rerecord(offline, cal["layer_tol"], fresh=fresh_tol_at(
                    cal["layer_tol"], dict(nm, layer_tol_derivation=cal["derivation"])))
                problems = [f"control {n}: no case fails at the new tol {cal['layer_tol']:.4g} (offline re-record)"
                            for n in lost]
                cal.update(rerecord="offline", problems=problems, ok=not problems,
                           controls_before={n: (c or {}).get("min_failing_err") for n, c in offline.items()},
                           controls_after={n: c.get("min_failing_err") for n, c in after.items()})
                if not problems:
                    _mpath = os.path.join(S.task, "meta.json")
                    _meta = _json(_mpath, {}) or {}
                    _meta.setdefault("numerics", {})["negative_controls"] = after
                    _write_json(_mpath, _meta)
                    cal["checks_changed"] = _sync_control_checks(S.task, after)
            if cal["ok"]:
                r = subprocess.run([sys.executable, os.path.join(HERE, "task_scaffold.py"), "pin", "--task", S.task],
                                   capture_output=True, text=True)
                if r.returncode:
                    cal["ok"] = False
                    cal["problems"].append(f"task_scaffold pin failed: {(r.stdout + r.stderr)[-800:]}")
        finally:
            if cal["ok"]:
                _drop_backup(S.task)
            else:
                _restore_backup(S.task)
                cal["written"] = False
    _write_json(out_path, cal)
    return cal


def _recorded_noise(task, numerics):
    """BASELINE_NOISE max_rel_err and where it came from: the Freeze smoke's record in meta, else the
    native run-to-run noise verify_freeze measured (tasks frozen before the smoke recorded it)."""
    e = (numerics.get("baseline_noise") or {}).get("max_rel_err")
    if isinstance(e, (int, float)):
        return e, "meta.numerics.baseline_noise"
    for suffix in ("", ".controls"):
        path = os.path.join(os.path.dirname(os.path.dirname(task)), "verify", os.path.basename(task) + suffix + ".json")
        e = ((_json(path, {}) or {}).get("baseline_noise") or {}).get("max_rel_err")
        if isinstance(e, (int, float)):
            return e, path
    return None, None


def _task_control_names(task):
    root = os.path.join(task, "controls")
    return [n for n in (os.listdir(root) if os.path.isdir(root) else ())
            if os.path.isdir(os.path.join(root, n)) and not n.startswith(("_", "."))]


RECORDED_CONTROLS = ("negative_controls", "below_tol_controls")


def _apply(task, cal):
    """Write the calibrated tol into meta.json (undone by ``_restore_backup``)."""
    path = os.path.join(task, "meta.json")
    meta = _json(path, {}) or {}
    n = meta.setdefault("numerics", {})
    meta["tol"] = round(cal["layer_tol"], 6)
    n["layer_tol"] = meta["tol"]
    n["layer_tol_derivation"] = cal["derivation"]
    _write_json(path, meta)


MAX_STAGE_FILE_MB = 50


DRAFT_STAGES = "draft_stages.json"
# O2: the untouched ref_stages.py of the draft (contract_draft.DRAFT_REF)
DRAFT_REF = "draft_ref_stages.py"


def _top_functions(text):
    """{name: source lines} of the module's top-level functions; None when the text does not parse."""
    import ast
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    lines = text.splitlines()
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            out[node.name] = lines[start - 1:node.end_lineno]
    return out


def _line_delta(a, b):
    """(lines added, lines removed) from ``a`` to ``b`` (difflib, no context)."""
    import difflib
    add = rem = 0
    for ln in difflib.unified_diff(list(a), list(b), lineterm="", n=0):
        if ln.startswith(("+++", "---", "@@")):
            continue
        if ln.startswith("+"):
            add += 1
        elif ln.startswith("-"):
            rem += 1
    return add, rem


def draft_diff(contract):
    """What the Contract changed from its draft -- a record for finish.json, never part of the verdict.

    Per stage of the final stages.json: ``ref`` -- its top-level ``def <stage id>`` in ref_stages.py against
    the draft's (draft_ref_stages.py): ``unchanged`` / ``changed`` (``added`` / ``removed`` lines) / ``new``
    (no such function in the draft) / ``absent`` (none in the final file); ``draft_stub``: the draft's function
    raised NotImplementedError; ``numerics_changed``: its stages.json numerics differ from draft_stages.json's
    (None for a stage the draft did not have). ``file``: the whole ref_stages.py; ``numerics_changed``: the
    top-level stages.json numerics. ``{"available": False, "reason"}`` without the draft files (a contract
    drafted before the draft ref was kept)."""
    contract = os.path.abspath(contract)
    try:
        with open(os.path.join(contract, DRAFT_REF)) as fh:
            draft_text = fh.read()
        with open(os.path.join(contract, "ref_stages.py")) as fh:
            final_text = fh.read()
    except OSError as e:
        return {"available": False, "reason": f"{type(e).__name__}: {e.filename}"}
    dstages = _json(os.path.join(contract, DRAFT_STAGES))
    fstages = _json(os.path.join(contract, "stages.json"), {}) or {}
    dfun, ffun = _top_functions(draft_text), _top_functions(final_text)
    add, rem = _line_delta(draft_text.splitlines(), final_text.splitlines())
    out = {"available": True, "file": {"added": add, "removed": rem}, "stages": {},
           "numerics_changed": ((dstages or {}).get("numerics") != fstages.get("numerics")
                                if isinstance(dstages, dict) else None)}
    dby = {s.get("id"): s for s in stage_list(dstages or [])} if dstages is not None else {}
    for st in stage_list(fstages):
        sid = st.get("id")
        rec = {}
        d = (dfun or {}).get(sid)
        f = (ffun or {}).get(sid)
        if dfun is None or ffun is None:
            rec["ref"] = "unparsed"
        elif f is None:
            rec["ref"] = "absent"
        elif d is None:
            rec["ref"] = "new"
            rec["added"], rec["removed"] = len(f), 0
        else:
            a, r = _line_delta(d, f)
            rec["ref"] = "unchanged" if not (a or r) else "changed"
            rec["added"], rec["removed"] = a, r
        rec["draft_stub"] = bool(d) and any("raise NotImplementedError" in ln for ln in d)
        rec["numerics_changed"] = (dby[sid].get("numerics") != st.get("numerics")) if sid in dby else None
        out["stages"][sid] = rec
    out["changed_stages"] = sorted(s for s, r in out["stages"].items() if r["ref"] not in ("unchanged",))
    return out


# A template_skip has to name a fact someone can check, not an opinion. "fit fails:" (V2): fit-params found no
# value of the template's declared switches within tol on the Freeze capture (C/fit_params.json: the stage
# ``uncovered``, written for the current ref_stages.py / stages.json).
SKIP_PREFIXES = ("derive rejects:", "resolve fails:", "cut changed:", "no template:", "fit fails:")


def _skip_problem(st, final_ids):
    """None when ``st`` carries a checkable ``template_skip``, else what is wrong with it."""
    s = st.get("template_skip")
    if not isinstance(s, str) or not s.strip():
        return (f"stage {st.get('id')}: no template and no template_skip (say why, starting with one of "
                f"{list(SKIP_PREFIXES)})")
    low = s.strip().lower()
    pre = next((p for p in SKIP_PREFIXES if low.startswith(p)), None)
    if pre is None:
        return f"stage {st.get('id')}: template_skip {s!r} does not start with one of {list(SKIP_PREFIXES)}"
    rest = s.strip()[len(pre):].strip()
    if not rest:
        return f"stage {st.get('id')}: template_skip {s!r} gives no reason after {pre!r}"
    if pre == "cut changed:":
        ids = [x for x in re.split(r"[\s,;]+", rest) if x]
        unknown = [x for x in ids if x not in final_ids]
        if not ids or unknown:
            return (f"stage {st.get('id')}: template_skip 'cut changed:' must list the new stage ids of "
                    f"stages.json (unknown: {unknown or ids})")
    return None


def _template_derives(st, req, widths):
    """``(ok, reasons)``: does the template request ``req`` resolve and derive on stage ``st``'s own ports
    (``stage_templates.match``, CPU)? ``(None, [why])`` when the check itself cannot run."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    try:
        import stage_templates as ST
        req = dict(req or {})
        gfx = (req.get("deploy") or {}).get("gfx") or "gfx942"
        fw = (req.get("backend") or "").rpartition("/")[0] or "vllm"
        # the op_spec fields params.derive reads, as stage_scaffold.py build writes them from stages.json
        ospec = {"inputs": st.get("inputs") or [], "outputs": st.get("outputs") or [],
                 "weights": st.get("weights") or [], "widths": widths or [1], "tp": st.get("tp", 1),
                 **({"allreduce": dict(st["allreduce"])} if isinstance(st.get("allreduce"), dict) else {})}
        r = ST.match(dict(st, template=req), ospec, {"gfx": gfx, "framework": fw})
    except Exception as e:  # a request this check cannot evaluate is not evidence either way
        return None, [f"{type(e).__name__}: {e}"]
    if r is None:
        return None, ["no template request"]
    return bool(r.get("ok")), list(r.get("reasons") or [])


def _resolve_fails(req):
    """The backend table's reasons for ``req`` (empty: it resolves)."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    try:
        import stage_templates as ST
        return ST._resolve(dict(req or {}), (req.get("backend") or "").rpartition("/")[0] or "vllm")[2]
    except Exception as e:
        return [f"{type(e).__name__}: {e}"]


def _fit_fails_problem(contract, sid, req):
    """None when ``C/fit_params.json`` backs a ``fit fails:`` skip of stage ``sid`` (its record is ``uncovered``
    for the draft's template op, and the file was written for the current ref_stages.py / stages.json), else
    the problem."""
    if not contract:
        return f"stage {sid}: template_skip 'fit fails:' cannot be checked here (no contract dir)"
    fp = _json(os.path.join(os.path.abspath(contract), FIT_FILE))
    if not isinstance(fp, dict):
        return (f"stage {sid}: template_skip says fit fails, but there is no {FIT_FILE}: run contract_stage.py "
                f"fit-params (it records the stages no template switch reproduces)")
    rec = (fp.get("stages") or {}).get(sid) or {}
    if rec.get("status") != "uncovered":
        return (f"stage {sid}: template_skip says fit fails, but {FIT_FILE} records the stage "
                f"{rec.get('status') or 'not at all'!r}, not 'uncovered'")
    if req.get("op") and rec.get("op") != req.get("op"):
        return (f"stage {sid}: template_skip says fit fails, but {FIT_FILE} fitted template {rec.get('op')!r}, "
                f"not the draft's {req.get('op')!r}")
    if fp.get("refs_sha_after") != refs_sha(contract):
        return (f"stage {sid}: template_skip says fit fails, but {FIT_FILE} was written for another "
                f"ref_stages.py / stages.json: re-run fit-params (it carries the stage's uncovered record forward)")
    return None


def _verified_skip(sid, d, f, widths, contract=None):
    """None when the final stage ``f``'s ``template_skip`` for the draft's request ``d["template"]`` holds up
    when re-checked by script, else the problem. ``derive rejects:`` re-runs the draft's request on the final
    stage's ports, ``resolve fails:`` re-resolves it; ``no template:`` is not a reason for a stage whose draft
    request derives (the draft proved a library template covers it -- e.g. a backend that runs router and
    experts in one monolithic call: both templates are read off that call)."""
    req = d.get("template") or {}
    low = (f.get("template_skip") or "").strip().lower()
    if low.startswith("derive rejects:"):
        ok, _ = _template_derives(f, req, widths)
        if ok:
            return (f"stage {sid}: template_skip says derive rejects it, but the draft's request "
                    f"{req.get('op')!r} resolves and derives on the stage's ports in stages.json: keep the template")
    elif low.startswith("resolve fails:"):
        if not _resolve_fails(req) and req.get("backend"):
            return (f"stage {sid}: template_skip says resolve fails, but the draft's request {req.get('op')!r} "
                    f"resolves on {req.get('backend')}: keep the template")
    elif low.startswith("no template:"):
        ok, _ = _template_derives(d, req, widths)
        if ok:
            return (f"stage {sid}: 'no template:' but the draft's request {req.get('op')!r} resolves and derives "
                    f"on the draft's ports (a library template covers this stage): keep the template, or give a "
                    f"checkable 'derive rejects:' / 'resolve fails:' / 'cut changed:' / 'fit fails:' reason")
    elif low.startswith("fit fails:"):
        return _fit_fails_problem(contract, sid, req)
    return None


def template_keep_problems(contract):
    """``(problems, warnings)``: the final stages.json against the draft's (``draft_stages.json``).

    A stage the draft gave a ``template`` keeps one, or says why not in ``template_skip``; when the cut
    changed (other stage ids), every new stage requests a template or carries a ``template_skip``. A
    contract without a draft (written before ``contract_stage.py draft`` kept one) is not checked.

    The reasons are re-checked by script where they can be (``_verified_skip``): ``derive rejects:`` must
    really be rejected by the template's ``params.derive`` on the stage's ports, ``resolve fails:`` by the
    backend table, and ``no template:`` is refused for a stage whose draft request derives. A draft stage
    that requested a template which derives on its draft ports may not disappear (merged into another
    stage) unless a final stage splits it (``replaced_by``); one whose request does not derive may (a
    warning)."""
    contract = os.path.abspath(contract)
    draft = _json(os.path.join(contract, DRAFT_STAGES))
    if draft is None:
        return [], [f"no {DRAFT_STAGES}: the template keep check is skipped (contract not drafted by "
                    f"contract_stage.py draft)"]
    final_doc = _json(os.path.join(contract, "stages.json"), {}) or {}
    final = stage_list(final_doc)
    d_by = {s.get("id"): s for s in stage_list(draft)}
    f_by = {s.get("id"): s for s in final}
    widths = (final_doc.get("widths") if isinstance(final_doc, dict) else None) or draft.get("widths") or [1]
    problems, warnings = [], []
    for sid, d in d_by.items():
        f = f_by.get(sid)
        if d.get("template") and f is None:
            ok, why = _template_derives(d, d["template"], draft.get("widths") or widths)
            if ok:
                problems.append(f"stage {sid}: the draft's template request {(d['template'] or {}).get('op')!r} "
                                f"derives on the draft's ports, but stages.json has no stage {sid} (merged into "
                                f"another stage?): keep it as its own stage -- a backend that runs it in one call "
                                f"with its neighbour is not a reason, the tables map both templates onto that call")
            else:
                warnings.append(f"stage {sid}: dropped with its template request "
                                f"{(d['template'] or {}).get('op')!r}, which does not derive on the draft's ports "
                                f"({'; '.join(why)[:200]})")
            continue
        if not d.get("template") or f is None or f.get("replaced_by") or f.get("template"):
            continue
        p = _skip_problem(f, set(f_by)) or _verified_skip(sid, d, f, widths, contract=contract)
        if p:
            problems.append(p + f" (the draft requested template {(d['template'] or {}).get('op')!r})")
    if set(f_by) != set(d_by):
        for sid in sorted(set(f_by) - set(d_by)):
            f = f_by[sid]
            if f.get("replaced_by") or f.get("template"):
                continue
            p = _skip_problem(f, set(f_by))
            if p:
                problems.append(p + " (a stage the draft's cut does not have)")
    problems += kv_write_keep_problems(final)
    return problems, warnings


FIT_FILE = "fit_params.json"
DELTA_FILE = "table_delta.json"
AR_KEY = "@allreduce.round"
# W8: the all-reduce's fp32 summation order (stages.json ``allreduce.order``; absent = "exact", the float64 sum
# every Contract before W8 has). ref_stage_lib.AR_ORDERS / allreduce_seq model the values.
AR_ORDER_KEY = "@allreduce.order"
AR_ORDERS = ("exact", "rank_asc", "self_first", "owner_first")
AR_FIELDS = {AR_KEY: "round", AR_ORDER_KEY: "order"}
_CANDIDATES = {}


def ar_field_value(st, key):
    """``st``'s value of an all-reduce switch key (``allreduce.round`` / ``allreduce.order``; the order absent =
    ``"exact"``), else None."""
    ar = st.get("allreduce") if isinstance(st.get("allreduce"), dict) else {}
    if key == AR_ORDER_KEY:
        return ar.get("order", "exact") if "round" in ar else None
    return ar.get(AR_FIELDS[key])


def ar_order_values(value):
    """The base orders an ``allreduce.order`` value can resolve to (a size bucket: every branch); None when
    malformed."""
    try:
        got = _lib().parse_order(value)
    except (ValueError, TypeError):
        return None
    if isinstance(got, str):
        return {got}
    _unit, rows, last = got
    return {o for _inc, _n, o in rows} | {last}


# W8: the orders a fused / desc kernel builds without stating them: mk_runtime allreduce_sum's default
# (rank_asc) and the pre-W8 float64 reference (exact) that the derived tol covers
AR_DEFAULT_ORDERS = ("exact", "rank_asc")


def ar_order_warnings(stages):
    """W8 check-refs / finish warnings about ``allreduce.order`` (records, never problems; a stage without
    ``allreduce.order`` gets none, so every pre-W8 Contract gets none):
    - an order without ``allreduce.round``: the reference and the templates ignore it (the float64 sum);
    - an order other than exact / rank_asc on a stage without a template: its fused / desc kernel must call
      ``allreduce_sum(..., order=...)`` (or add in that order inline), and no gate checks that."""
    out = []
    for st in stage_list(stages):
        ar = st.get("allreduce") if isinstance(st.get("allreduce"), dict) else {}
        if "order" not in ar or st.get("replaced_by"):
            continue
        sid, value = st.get("id"), ar["order"]
        if "round" not in ar:
            out.append(f"stage {sid}: allreduce.order {value!r} without allreduce.round is ignored (the reference "
                       f"sums in float64, a template refuses it at tp > 1): state allreduce.round too, or drop it")
            continue
        t = st.get("template")
        vals = ar_order_values(value)
        if not (isinstance(t, dict) and t.get("op")) and sid in ar_stage_ids([st]) and vals is not None \
                and not vals <= set(AR_DEFAULT_ORDERS):
            out.append(f"stage {sid}: allreduce.order {value!r} on a stage without a template: its fused / desc "
                       f"kernel must pass allreduce_sum(..., order=...) for this width (or add in that order "
                       f"inline); no gate checks it (the capture cannot see the order)")
    return out


def template_candidates(op):
    """``CANDIDATES`` of op template ``op`` (``{key: tuple}``; ``{}`` without one or when it does not load). Loaded
    with ``sys.dont_write_bytecode`` on: nothing is written under knowledge/."""
    if op not in _CANDIDATES:
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        old = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            import stage_templates as ST
            c = getattr(ST.load_params(op), "CANDIDATES", None) if op in ST.available() else None
            _CANDIDATES[op] = {k: tuple(v) for k, v in c.items()} if isinstance(c, dict) else {}
        except Exception:  # noqa: BLE001  (a record; never a verdict)
            _CANDIDATES[op] = {}
        finally:
            sys.dont_write_bytecode = old
    return dict(_CANDIDATES[op])


def stage_switch_keys(st, cands):
    """The CANDIDATES keys that apply to stage ``st``: an op_params key it holds, ``@allreduce.round`` when the
    stage has ``allreduce.round``, or (W8) ``@allreduce.order`` when it has ``allreduce.round`` and
    ``allreduce.order`` (fit-params adds the order key for a stage without one only when run-local probe evidence
    names it: ``--ar-probe``)."""
    op_params = ((st.get("template") or {}).get("op_params") or {})
    ar = st.get("allreduce") if isinstance(st.get("allreduce"), dict) else {}
    return [k for k in cands if (k == AR_KEY and "round" in ar)
            or (k == AR_ORDER_KEY and "round" in ar and "order" in ar)
            or (k not in AR_FIELDS and k in op_params)]


def template_binding(contract, stages, reads):
    """``(record, warnings)``: per stage with a ``template``, which of its template's CANDIDATES switches the
    reference read through ``ref_stage_lib.TemplateParams`` (``read``) and which it never did (``unread``), and a
    warning naming the template stages that read none -- fit-params cannot vary a switch the reference hard-codes.
    A record only. ``(None, [])`` for the untouched draft reference (``draft_ref_stages.py``: the emitters write
    literals) and for a contract without template stages."""
    contract = os.path.abspath(contract)
    try:
        with open(os.path.join(contract, "ref_stages.py"), "rb") as fh:
            ref = fh.read()
        with open(os.path.join(contract, DRAFT_REF), "rb") as fh:
            if fh.read() == ref:
                return None, []
    except OSError:
        pass
    rec, none_read = {}, []
    for st in stage_list(stages):
        t = st.get("template")
        if not isinstance(t, dict) or not t.get("op") or st.get("replaced_by"):
            continue
        keys = stage_switch_keys(st, template_candidates(t["op"]))
        read = [k for k in keys if (st.get("id"), k) in reads]
        rec[st.get("id")] = {"op": t["op"], "read": read, "unread": [k for k in keys if k not in read]}
        if keys and not read:
            none_read.append(st.get("id"))
    if not rec:
        return None, []
    w = ([f"template stages {none_read}: ref_stages.py reads none of their template switches through "
          f"ref_stage_lib.TemplateParams (_OP), so fit-params cannot vary them (layer_architect step 3)"]
         if none_read else [])
    return rec, w


def fit_summary(contract):
    """finish's record of fit-params (never a problem): ``{ran, file, table_delta, stages{sid: {status, changed}},
    consistent, warnings}``. ``consistent``: stages.json holds the selected value of every switch fit-params
    confirmed or changed. A warning when the draft reported a version mismatch and fit-params never ran, and
    one naming the stages fit-params kept because their old op_params pass check-refs (``skipped_refs_pass``)."""
    contract = os.path.abspath(contract)
    fp = _json(os.path.join(contract, FIT_FILE))
    vm = (_json(os.path.join(contract, "draft_report.json"), {}) or {}).get("version_mismatch") or []
    if not isinstance(fp, dict):
        w = ([f"the draft reported a version mismatch ({sorted({str((x or {}).get('table')) for x in vm})}) and "
              f"fit-params never ran: the table-derived op_params of those stages were not checked against the "
              f"capture"] if vm else [])
        return {"ran": False, "file": None, "table_delta": None, "stages": {}, "consistent": None, "warnings": w}
    by_id = {s.get("id"): s for s in stage_list(_json(os.path.join(contract, "stages.json"), {}) or {})}
    stages, consistent, w = {}, True, []
    for sid, r in (fp.get("stages") or {}).items():
        r = r or {}
        stages[sid] = {"status": r.get("status"), "changed": {k: [v.get("from"), v.get("to")]
                                                              for k, v in (r.get("changed") or {}).items()}}
        if r.get("status") in ("confirmed", "changed") and isinstance(r.get("selected"), dict):
            st = by_id.get(sid) or {}
            op_params = ((st.get("template") or {}).get("op_params") or {})
            ar = st.get("allreduce") if isinstance(st.get("allreduce"), dict) else {}
            for k, v in r["selected"].items():
                have = ar_field_value(st, k) if k == AR_ORDER_KEY else (ar.get("round") if k == AR_KEY
                                                                         else op_params.get(k))
                if have != v:
                    consistent = False
                    w.append(f"fit-params: stage {sid} {k} is {have!r} "
                             f"in stages.json, fit-params selected {v!r}")
    skipped = [sid for sid, r in (fp.get("stages") or {}).items() if (r or {}).get("status") == "skipped_refs_pass"]
    if skipped:
        # only the mismatched tables behind the skipped stages (the draft entry names the stage, or is its backend)
        tables = sorted({str((x or {}).get("table")) for x in vm for sid in skipped
                         if sid in ((x or {}).get("stages") or [])
                         or ((x or {}).get("table") and (x or {}).get("table")
                             == ((fp["stages"].get(sid) or {}).get("backend")))})
        w.append((f"version mismatch ({tables}), old op_params pass check-refs, not re-fitted: " if tables else
                  "old op_params pass check-refs, not re-fitted: ")
                 + f"stages {skipped} (fit_params=auto; fit-params --all re-fits them)")
    if fp.get("dry_run"):
        w.append(f"{FIT_FILE} is from a --dry-run: nothing was written")
    elif fp.get("refs_sha_after") != refs_sha(contract):
        w.append(f"ref_stages.py / stages.json changed after fit-params ({FIT_FILE} records other files)")
    return {"ran": True, "file": os.path.join(contract, FIT_FILE),
            "table_delta": os.path.join(contract, DELTA_FILE) if os.path.isfile(os.path.join(contract, DELTA_FILE))
            else None, "verdict": fp.get("verdict"), "stages": stages, "consistent": consistent, "warnings": w}


def kv_write_keep_problems(final):
    """P9 (docs/perf_tools.md): a stage that receives the KV cache (``kv: true``)
    keeps the ``kv_write`` declaration ``contract_draft`` gives it, or says in ``kv_write_skip`` why its call
    writes nothing (e.g. "the cache is written by stage qk_rope"). Without the declaration the stage gate
    never checks the write: a candidate that leaves the cache alone passes every single-step stage case and
    fails only in Fuse's multi-step sequences (mk_fast full_moe attn, 2026-11-14)."""
    out = []
    for f in final:
        if not f.get("kv") or f.get("replaced_by") or isinstance(f.get("kv_write") or f.get("state_write"), dict):
            continue
        s = f.get("kv_write_skip")
        if not isinstance(s, str) or not s.strip():
            out.append(f"stage {f.get('id')}: kv: true without kv_write (the stage gate cannot see whether the "
                       f"current token reaches the cache) and no kv_write_skip saying why this stage writes "
                       f"nothing")
    return out


def smoke_problems(contract, stage_root, now):
    """``stage_scaffold.py`` build + smoke: every stage of stages.json built from the current refs, smoked ok."""
    smoke = _json(os.path.join(stage_root, "smoke.json"))
    build = _json(os.path.join(stage_root, "build.json"))
    if not isinstance(smoke, dict) or not isinstance(build, dict):
        return ["no stage_scaffold.py build + smoke under the stage root"]
    problems = []
    if not smoke.get("ok"):
        problems.append(f"stage smoke failed: {(smoke.get('problems') or [])[:5]}")
    if build.get("refs_sha") != now or smoke.get("refs_sha") != now:
        problems.append("ref_stages.py / stages.json changed after the stage dirs were built and smoked")
    stamp = {s.get("id"): s.get("built_at") for s in build.get("stages") or []}
    rebuilt = sorted(s.get("id") for s in smoke.get("stages") or [] if stamp.get(s.get("id")) != s.get("built_at"))
    if rebuilt:
        problems.append(f"stage dirs rebuilt after their smoke: {rebuilt}")
    want = {s.get("id") for s in stage_list(_json(os.path.join(contract, "stages.json"), []) or [])}
    smoked = {s.get("id") for s in smoke.get("stages") or [] if s.get("ok")}
    if want - smoked:
        problems.append(f"stages not built + smoked: {sorted(want - smoked)}")
    return problems


# The op_spec fields a workflow keeps per stage in the brief finish summary: identity, entry, harness switches
# and the rules (which point the author at AUTHORING.md, where the template, the skeleton slot and the native
# sources are spelled out), the efficiency requirement stage_scaffold writes (``description``, design v3 §6.2) and
# a tp > 1 stage's ``allreduce``. The rest stays in C/finish.json and the stage dir's op_spec.json.
BRIEF_OP_SPEC = ("op_kind", "stage", "layer_kind", "tp", "layer_tp", "native_op", "authoring", "entry",
                 "device_function", "inputs", "outputs", "weights", "widths", "dtype", "regime", "cuda_graph_safe",
                 "runtime_dir", "target_language", "rules", "workload", "workload_path", "description", "allreduce")
BRIEF_WARNINGS = 10


def _brief_op_spec(spec):
    """The op_spec cut to ``BRIEF_OP_SPEC``, plus what the workflow reads from it about the op template:
    ``template`` as ``{op, ok, version, sha256}`` and ``reference_templates`` (the lane's "no op template
    fits this stage; read ..." hint)."""
    out = {k: v for k, v in spec.items() if k in BRIEF_OP_SPEC}
    t = spec.get("template")
    if isinstance(t, dict) and any(k in t for k in ("op", "ok")):
        out["template"] = {k: t.get(k) for k in ("op", "ok", "version", "sha256") if k in t}
    if spec.get("reference_templates"):
        out["reference_templates"] = list(spec["reference_templates"])
    return out


def finish_brief(r):
    """``cmd_finish``'s result made small enough for a runner agent to return verbatim (the full object is
    C/finish.json): per stage ``{id, task_dir, tp, native_op, op_spec}`` with the op_spec cut to
    ``BRIEF_OP_SPEC``; the first ``BRIEF_WARNINGS`` warnings and a count of the rest."""
    out = {k: v for k, v in r.items() if k not in ("stages", "warnings")}
    w = list(r.get("warnings") or [])
    out["warnings"] = w[:BRIEF_WARNINGS] + ([f"... {len(w) - BRIEF_WARNINGS} more in finish.json"]
                                             if len(w) > BRIEF_WARNINGS else [])
    out["stages"] = [{"id": s.get("id"), "task_dir": s.get("task_dir"), "tp": s.get("tp"),
                      "native_op": s.get("native_op"), "op_spec": _brief_op_spec(s.get("op_spec") or {})}
                     for s in r.get("stages") or []]
    out["brief"] = True
    return out


REFUSALS_FILE = "refusals.json"
REFUSALS_SCHEMA = "mk_refusals/1"
REFUSAL_FALLBACKS = ("native",)


def load_refusals(contract):
    """``(refusals, problems)`` of ``C/refusals.json`` (design v3 §7.3 #1): ``{"schema": "mk_refusals/1",
    "refusals": [{"what", "reason", "fallback": "native"}]}``, written by the Contract (an empty list is a
    valid answer). Missing or malformed -> problems; handback.py builds support.json's refusals from it."""
    path = os.path.join(os.path.abspath(contract), REFUSALS_FILE)
    if not os.path.isfile(path):
        return [], [f"no {REFUSALS_FILE}: the Contract writes its refusals there (an empty list when it has none)"]
    doc = _json(path)
    if not isinstance(doc, dict) or doc.get("schema") != REFUSALS_SCHEMA or not isinstance(doc.get("refusals"), list):
        return [], [f"{REFUSALS_FILE} is not {{\"schema\": \"{REFUSALS_SCHEMA}\", \"refusals\": [...]}}"]
    out, problems = [], []
    for i, r in enumerate(doc["refusals"]):
        if not isinstance(r, dict):
            problems.append(f"{REFUSALS_FILE} refusals[{i}] is not an object")
            continue
        bad = [k for k in ("what", "reason") if not isinstance(r.get(k), str) or not r[k].strip()]
        if bad:
            problems.append(f"{REFUSALS_FILE} refusals[{i}]: no {'/'.join(bad)}")
        if r.get("fallback") not in REFUSAL_FALLBACKS:
            problems.append(f"{REFUSALS_FILE} refusals[{i}]: fallback {r.get('fallback')!r} (must be one of {REFUSAL_FALLBACKS})")
        if not bad:
            out.append({"what": r["what"].strip(), "reason": r["reason"].strip(), "fallback": r.get("fallback")})
    return (out if not problems else []), problems


def cmd_finish(task, contract, stage_root, max_file_mb=MAX_STAGE_FILE_MB):
    """What the Contract left on disk, re-read: the verdict the workflow uses instead of the agent's ok."""
    contract = os.path.abspath(contract)
    problems = []
    cal = _json(os.path.join(contract, "calibration.json"))
    chk = _json(os.path.join(contract, "ref_check.json"))
    now = refs_sha(contract)
    if not isinstance(chk, dict):
        problems.append("no ref_check.json: check-refs never ran")
    else:
        if not chk.get("ok"):
            problems.append(f"check-refs did not pass: {chk.get('problems')}")
        if chk.get("all_steps") is not True:
            problems.append("check-refs ran on a subset of the captured steps (--steps): run it on all")
        if chk.get("refs_sha") != now:
            problems.append("ref_stages.py / stages.json changed after the last check-refs")
    if not isinstance(cal, dict):
        problems.append("no calibration.json: calibrate never ran")
    else:
        if not (cal.get("ok") and cal.get("written")):
            problems.append(f"calibrate --write did not pass (ok={cal.get('ok')}, written={cal.get('written')}): "
                            f"{cal.get('problems')}")
        if cal.get("all_steps") is not True:
            problems.append("calibrate measured a subset of the captured steps (--steps)")
        if cal.get("refs_sha") != now:
            problems.append("ref_stages.py / stages.json changed after calibrate --write")
        meta = _json(os.path.join(os.path.abspath(task), "meta.json"), {}) or {}
        lt = (meta.get("numerics") or {}).get("layer_tol")
        if not isinstance(lt, (int, float)) or not isinstance(cal.get("layer_tol"), (int, float)) \
                or abs(lt - round(cal["layer_tol"], 6)) > 1e-9 or meta.get("tol") != lt:
            problems.append(f"meta.json tol {meta.get('tol')} / numerics.layer_tol {lt} is not the calibrated "
                            f"{cal.get('layer_tol')}")
    stage_root = os.path.abspath(stage_root)
    big, total = [], 0
    if not os.path.isdir(stage_root) or not any(
            os.path.isdir(os.path.join(stage_root, d)) for d in os.listdir(stage_root)):
        problems.append(f"no stage task dir under {stage_root}")
    else:
        for root, _, files in os.walk(stage_root):
            for f in files:
                p = os.path.join(root, f)
                try:
                    size = os.path.getsize(p)
                except OSError:
                    continue
                total += size
                if size > max_file_mb * 2 ** 20:
                    big.append(f"{os.path.relpath(p, stage_root)} ({size / 2 ** 20:.0f}MB)")
    if big:
        problems.append(f"stage dirs hold files over {max_file_mb}MB (weights belong in the layer task, "
                        f"read by path): {big[:5]}")
    if total > max_file_mb * 2 ** 20:
        problems.append(f"stage dirs total {total / 2 ** 20:.0f}MB > {max_file_mb}MB")
    problems += smoke_problems(contract, stage_root, now)
    np_, warnings = native_sources_problems(contract, task)
    problems += np_
    tk, tkw = template_keep_problems(contract)
    problems += tk
    warnings = list(warnings) + tkw
    refusals, rp = load_refusals(contract)
    sj = _json(os.path.join(contract, "stages.json"), {}) or {}
    warnings += ar_order_warnings(sj)
    problems += rp
    smoked = (_json(os.path.join(stage_root, "smoke.json"), {}) or {}).get("stages") or []
    sj = _json(os.path.join(contract, "stages.json"), {}) or {}
    declared = stage_list(sj)
    order = {s.get("id"): i for i, s in enumerate(declared)}
    rows = []
    for s in sorted(smoked, key=lambda s: order.get(s.get("id"), len(order))):
        spec = _json(os.path.join(s.get("task_dir") or "", "op_spec.json"))
        if not isinstance(spec, dict):
            problems.append(f"{s.get('id')}: no op_spec.json in its stage dir (built by an older stage_scaffold.py)")
        d = next((x for x in declared if x.get("id") == s.get("id")), {})
        rows.append({**{k: d[k] for k in ("native_op", "inputs", "outputs") if k in d},
                     "id": s.get("id"), "task_dir": s.get("task_dir"), "tp": s.get("tp"), "op_spec": spec or {}})
    layer_tol = (cal or {}).get("layer_tol") if isinstance(cal, dict) else None
    numerics = dict(sj.get("numerics") or {}) if isinstance(sj, dict) else {}
    if layer_tol is not None:
        numerics.update(layer_tol=layer_tol, layer_tol_derivation=(cal or {}).get("derivation"))
    out = {"ok": not problems, "problems": problems, "warnings": warnings, "refs_sha": now, "stages": rows,
           "stage_root_mb": round(total / 2 ** 20, 1), "layer_tol": layer_tol, "refusals": refusals,
           # Enough to continue from disk when the Contract agent never returned.
           "contract": {"stages_json": os.path.join(contract, "stages.json"),
                        "ref_stages": os.path.join(contract, "ref_stages.py"),
                        "widths": sj.get("widths") if isinstance(sj, dict) else None, "numerics": numerics}}
    # O2: what the architect changed from the draft (a record; it never enters ``ok`` / ``problems``)
    try:
        out["draft_diff"] = draft_diff(contract)
    except Exception as e:  # noqa: BLE001  (a record must not break the verdict)
        out["draft_diff"] = {"available": False, "reason": f"{type(e).__name__}: {e}"}
    # V2: what fit-params did (a record; it never enters ``ok`` / ``problems``)
    try:
        out["fit_params"] = fit_summary(contract)
        out["warnings"] = list(out["warnings"]) + list(out["fit_params"].get("warnings") or [])
    except Exception as e:  # noqa: BLE001  (a record must not break the verdict)
        out["fit_params"] = {"ran": None, "error": f"{type(e).__name__}: {e}"}
    _write_json(os.path.join(contract, "finish.json"), out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inspect")
    p.add_argument("--task", required=True)
    for name in ("check-refs", "calibrate"):
        q = sub.add_parser(name)
        q.add_argument("--task", required=True)
        q.add_argument("--contract", required=True, help="dir with stages.json and ref_stages.py")
        q.add_argument("--steps", type=int, default=0, help="first N captured steps only (default all)")
        if name == "calibrate":
            q.add_argument("--noise", type=float, default=None, help="BASELINE_NOISE max_rel_err (default: meta)")
            q.add_argument("--write", action="store_true", help="write the tol into meta.json and re-pin")
            q.add_argument("--rerun-controls", action="store_true",
                           help="GPU: run the task controls at 3 x layer_tol (needed unless Freeze already "
                                "proved it, and after strengthening a control); with --write, re-record them")
    f = sub.add_parser("finish", help="re-read what the Contract wrote; CONTRACT_FINISH: PASS|FAIL")
    f.add_argument("--task", required=True)
    f.add_argument("--contract", required=True)
    f.add_argument("--stage-root", required=True)
    f.add_argument("--max-file-mb", type=float, default=MAX_STAGE_FILE_MB)
    f.add_argument("--brief", action="store_true",
                   help="print a compact summary (C/finish.json still gets the full object): what a workflow "
                        "runner agent has to hand back verbatim, so it must stay small")
    n = sub.add_parser("native-sources", help=f"check C/{NATIVE_SOURCES}; NATIVE_SOURCES: PASS|FAIL")
    n.add_argument("--contract", required=True)
    fp = sub.add_parser("fit-params", help="fit the template stages' op_params from the Freeze capture (V2); "
                                           "CONTRACT_FIT: PASS|UNCOVERED|FAIL")
    fp.add_argument("--task", required=True)
    fp.add_argument("--contract", required=True)
    fp.add_argument("--stages", default="", help="comma-separated stage ids (default: every template stage; "
                                                  "without --all only those check-refs fails on are fitted)")
    fp.add_argument("--cap", type=int, default=64, help="candidates per stage: the full grid up to this many, "
                                                        "else greedy coordinate descent within it")
    fp.add_argument("--dry-run", action="store_true", help="write only fit_params.json (stages.json untouched)")
    fp.add_argument("--all", action="store_true",
                    help="fit every template stage (the V2 behaviour); default (auto): only the template stages "
                         "a covering check-refs check fails on, the others are recorded skipped_refs_pass")
    fp.add_argument("--hints", default="", metavar="DIR",
                    help="opt-in (default off): read earlier runs' table deltas from DIR as extra candidates "
                         "(same image digest first, else same framework version) and, after a PASS, copy this "
                         "run's table_delta.json there (DIR/<framework>/<image digest>/<table>.json)")
    fp.add_argument("--ar-probe", default="", metavar="FILE[,FILE]",
                    help="opt-in (default off; W8): run-local all-reduce probe JSONs (w4.probe_ar_round/1) as evidence "
                         "for @allreduce.order, which the capture cannot observe; used only when the probe's image "
                         "digest / aiter version / world / arch match the task and its rows are confirmed")
    d = sub.add_parser("draft", help="recipe + backend table draft of stages.json / ref_stages.py")
    d.add_argument("--task", required=True)
    d.add_argument("--out", default="", help="CONTRACT_DIR (default: EVAL/contracts/_draft_<kind>)")
    d.add_argument("--check-refs", action="store_true",
                   help="run check-refs on the draft and record errors in draft_report.json")
    d.add_argument("--steps", type=int, default=2, help="with --check-refs, first N steps (default 2)")
    d.add_argument("--list-recipes", action="store_true")
    d.add_argument("--json-only", action="store_true", help="print only the JSON summary (no CONTRACT_DRAFT line)")
    d.add_argument("--framework", default="", help="vllm | sglang (default: the task's meta.framework.name)")
    i = sub.add_parser("identify", help="W2: run-local re-identification of what the draft could not map; writes "
                                        "only C/run_aliases.json and C/identify_report.json (never knowledge/)")
    i.add_argument("--task", required=True)
    i.add_argument("--contract", required=True)
    i.add_argument("--framework-src", default="", help="the framework source to probe (a checkout or the package "
                                                       "dir); default: the installed package")
    i.add_argument("--framework", default="", help="vllm | sglang (default: the task's meta.framework.name)")
    a = ap.parse_args(argv)
    if a.cmd == "identify":
        sys.dont_write_bytecode = True      # nothing may appear under knowledge/
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        import contract_identify as CI
        rep = CI.identify(a.task, a.contract, framework_src=a.framework_src or None, framework=a.framework or None)
        print(json.dumps(CI.brief(rep), indent=2, default=str))
        print(f"CONTRACT_IDENTIFY: {'ALIASES' if rep.get('run_aliases') else 'NONE'} "
              f"report={os.path.join(os.path.abspath(a.contract), CI.IDENTIFY_REPORT)}", file=sys.stderr)
        return 0
    if a.cmd == "fit-params":
        sys.dont_write_bytecode = True      # nothing may appear under knowledge/ (template params are imported)
    if getattr(a, "task", None) and os.path.isdir(a.task):
        _save_pre_contract(a.task)  # before anything of the Contract can change the frozen task (a strengthened control)
    if a.cmd == "draft":
        import contract_draft as CD
        if a.list_recipes:
            for r in CD.list_recipes():
                print(f"{r['id']}: {r.get('about', '')}")
            return 0
        meta = _json(os.path.join(a.task, "meta.json"), {}) or {}
        kind = meta.get("layer_kind") or "layer"
        out = a.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(a.task))),
                                    "contracts", f"_draft_{kind}")
        import frameworks
        fw = frameworks.get(a.framework or frameworks.name_of(meta)).name
        if a.framework and frameworks.name_of(meta) != fw:
            raise SystemExit(f"--framework {fw} but {a.task} was frozen on {frameworks.name_of(meta)}")
        r = CD.draft(a.task, out, check_refs=a.check_refs, steps=a.steps) if fw == "vllm" else \
            CD.draft(a.task, out, framework=fw, check_refs=a.check_refs, steps=a.steps)
        out = {k: r.get(k) for k in ("ok", "out_dir", "n_stages", "recipes", "check_refs", "problems")}
        if r.get("version_mismatch"):   # V1: only when some backend table is not aligned with the Freeze
            out["version_mismatch"] = r["version_mismatch"]
        if r.get("table_unresolved"):   # W2: only when a stage that wanted a table ended without a usable one
            out["table_unresolved"] = r["table_unresolved"]
        print(json.dumps(out, indent=2, default=str))
        if not a.json_only:
            print(f"CONTRACT_DRAFT: {'PASS' if r['ok'] else 'FAIL'} out={r['out_dir']}")
        return 0 if r["ok"] else 1
    if a.cmd == "fit-params":
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        import contract_fit
        return contract_fit.main_cli(a)
    if a.cmd == "native-sources":
        problems, warnings = native_sources_problems(a.contract)
        for w in warnings:
            print(f"[contract_stage] WARNING {w}")
        for p_ in problems:
            print(f"[contract_stage] PROBLEM {p_}")
        print(f"NATIVE_SOURCES: {'FAIL' if problems else 'PASS'}")
        return 1 if problems else 0
    if a.cmd == "finish":
        r = cmd_finish(a.task, a.contract, a.stage_root, a.max_file_mb)
        print(json.dumps(finish_brief(r) if a.brief else r, indent=1, default=str))
        print(f"CONTRACT_FINISH: {'PASS' if r['ok'] else 'FAIL'}", file=sys.stderr)
        return 0 if r["ok"] else 1
    if a.cmd == "inspect":
        print(json.dumps(cmd_inspect(a.task), indent=1, default=str))
        return 0
    if a.cmd == "check-refs":
        r = cmd_check_refs(a.task, a.contract, a.steps)
        for name, c in sorted(r["checks"].items()):
            print(f"[contract_stage] check {name} {c['stages']}: {'ok' if c['ok'] else 'FAIL'} "
                  f"max_err {c['max_err']:.4g} over {c['cases']} cases"
                  + (f"; {c['failures'][:3]}" if c["failures"] else "") + (f"; {c['errors'][:3]}" if c["errors"] else ""))
        if r["layer"]:
            print(f"[contract_stage] LAYER: {'ok' if r['layer']['ok'] else 'FAIL'} max_err {r['layer']['max_err']:.4g}")
        for p_ in r["problems"]:
            print(f"[contract_stage] PROBLEM {p_}")
        print(f"CONTRACT_REFS: {'PASS' if r['ok'] else 'FAIL'} report={os.path.join(os.path.abspath(a.contract), 'ref_check.json')}")
        return 0 if r["ok"] else 1
    r = cmd_calibrate(a.task, a.contract, noise=a.noise, write=a.write, rerun=a.rerun_controls, limit=a.steps)
    print(json.dumps({k: r.get(k) for k in ("layer_tol", "margin_tol", "derivation", "margin", "caught_at_margin",
                                            "weak_controls", "problems", "written")}, indent=1, default=str))
    print(f"CONTRACT_CALIBRATE: {'PASS' if r['ok'] else 'FAIL'} report={os.path.join(os.path.abspath(a.contract), 'calibration.json')}")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
