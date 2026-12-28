#!/usr/bin/env python3
"""Mechanical checks of a layer kind's stage contract (the architect's method copy; the verdict is LA/judge).

    contract_stage.py inspect   --task T                  what Freeze captured, for writing ref_stages.py
    contract_stage.py draft     --task T [--out DIR] [--check-refs]
                                                          recipes + backend table -> stages.json / ref_stages.py draft
    contract_stage.py check-refs --task T --contract C    every reference against the captured boundaries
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
    contract_stage.py stage-io-cost --task T --contract C [--steps N]
                                                          read-only, CPU: wall seconds of every STAGE_IO inputs +
                                                          ref (what each smoke leg recomputes); warnings only
    calibrate / finish / running-jobs / budget are refused (exit 2): the judge's (cold_verify.py dry|verify contract).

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

``check-refs`` writes ``C/ref_check.json`` and prints ``CONTRACT_REFS: PASS|FAIL``; it records the sha of
``ref_stages.py`` / ``stages.json`` it ran and the oracle fingerprint. The layer tol rule, the control margin and the
finish verdict are the judge's (``LA/judge/tol_rule.py``, ``contract_finish.py``).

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
# PORT (MKDEV2, method tool, unpinned): OLD kernel_workflow/layer/scripts/contract_stage.py @044c6464 copied whole for
# the architect's own runs (inspect, identify, native-sources, fit-params, check-refs as a self-check, stage-io-cost).
# The Contract VERDICT is never this file: it is LA/judge (cold_verify.py dry|verify contract). Changes: task modules
# load from <task>/mk_ut/ or <task>/hooks/ (Module A layout); cases.json is the OLD ut_manifest.json; the compare forms
# (layer_compare / topk_out / decoder_judge_fix) are the task's mk_ut/compare.py; siblings that were not carried
# (t0fix_profile, contract_opt_in, verify_freeze, frozen_guard, contract_checkrefs_par, freeze_layer) are optional.

import argparse
import fcntl
import hashlib
import importlib.machinery
import importlib.util
import contextlib
import io
import json
import math
import os
import re
import shutil
import sys
import time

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


# dev_t0fix p2 J1 (PLAN D8, notes/p2/gates.md §1.5): every module ``_sibling`` loads, named as a ``.py`` file so the
# judge-digest dependency walker (tests/test_judge_digest._direct_dependencies) sees the edge and the module is pinned;
# ``_sibling`` refuses a name not listed here (a new sibling is a reviewed edit of this tuple and of the pin).
SIBLING_FILES = ("contract_identify.py", "contract_checkrefs_par.py", "t0fix_profile.py", "contract_opt_in.py",
                 "verify_freeze.py", "frozen_guard.py", "decoder_judge_fix.py")


def _sibling(name):
    """The sibling script module ``name`` (``<HERE>/<name>.py``), loaded by its absolute path and cached in
    ``sys.modules``. A lazy ``import name`` depends on ``sys.path``: ``mp_harness`` (imported in-process by
    ``stage_scaffold.py native`` before ``native_sources_problems``) drops HERE from it, so that import failed
    (T02 / T03: ModuleNotFoundError contract_identify). A module of that name already loaded from another file is
    left alone (the copy next to this file is loaded privately); a copy of this file without the sibling next to it
    (a pinned ``_native/<v>/contract_stage.py``) gets an error naming the missing file."""
    if f"{name}.py" not in SIBLING_FILES:
        raise ImportError(f"{name}.py is not in contract_stage.SIBLING_FILES (the judge-digest dependency walker "
                          f"would not see it): add it there and pin it", name=name)
    path = os.path.join(HERE, f"{name}.py")
    mod = sys.modules.get(name)
    if mod is not None and os.path.abspath(getattr(mod, "__file__", None) or "") == path:
        return mod
    key = name if mod is None else f"_cs_sibling_{name}"
    if key in sys.modules:
        return sys.modules[key]
    if not os.path.isfile(path):
        raise ImportError(f"{name}.py is not next to {os.path.abspath(__file__)}: this copy of contract_stage.py "
                          f"cannot load its sibling {name!r} (run the contract_stage.py of the scripts dir)",
                          name=name, path=path)
    spec = importlib.util.spec_from_file_location(key, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(key, None)
        raise
    return mod


def _load_task_module(task, name):
    """A module vendored in the task dir (pinned with it), loaded by path (PORT: <task>/mk_ut/, <task>/hooks/, <task>/)."""
    import importlib.util
    path = next((p for p in (os.path.join(task, "mk_ut", f"{name}.py"), os.path.join(task, "hooks", f"{name}.py"))
                 if os.path.isfile(p)), os.path.join(task, f"{name}.py"))
    for d in (os.path.join(task, "hooks"), os.path.join(task, "mk_ut")):
        if os.path.isdir(d) and d not in sys.path:
            sys.path.insert(0, d)
    spec = importlib.util.spec_from_file_location(f"_cs_task_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def oracle_fingerprint(task):
    try:                            # PORT: freeze_layer not carried (Module A owns the freeze)
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        import freeze_layer
    except ImportError:
        return None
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


def flat_weights(payload):
    """The view ``Session.weights`` serves of one rank's payload: every name of every WEIGHT_KINDS dict, the first
    kind holding a name wins. Every weight a reference reads (``S.w(r, name)``, ``S.weights(r)[name]``) is a name of
    this view and nothing else of the payload; the S-1 audit compares exactly this view (``Session.audit_flat``)."""
    flat = {}
    for kind in WEIGHT_KINDS:
        for name, t in ((payload or {}).get(kind) or {}).items():
            flat.setdefault(name, t)
    return flat


class Session:
    """Read-only view of a frozen layer task: captured steps, boundaries, extras and weights."""

    def __init__(self, task):
        self.task = os.path.abspath(task)
        _ACTIVE_TASK[0] = self.task         # PORT: the compare forms come from this task's mk_ut/compare.py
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
        man = (_json(os.path.join(self.task, "cases.json"), None)                # PORT: Module A's case manifest
               or _json(os.path.join(self.task, "ut_manifest.json"), {}) or {})
        return man.get("weights_source") == "checkpoint"

    def _framework_name(self):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        try:
            import frameworks
        finally:
            sys.path.pop(0)
        return frameworks.name_of(self.meta)

    def _fetch_payloads(self):
        # the framework's generator rebuilds them, task-owned: prefix_live (the default framework), else
        # prefix_live_<fw> (kernel-ut's per-framework hooks, e.g. an SGLang task's workers)
        fw = self._framework_name()
        gen = "prefix_live" if fw == _fw().DEFAULT else f"prefix_live_{fw}"
        with _gpu_group(self.task, self.tp):
            return _load_task_module(self.task, gen).fetch_weights(self.task)

    def weights(self, rank):
        """The rank's loaded layer tensors by name (params, buffers, attrs and deep paths together)."""
        if rank not in self._w:
            if self._checkpoint_weights():
                payloads = self._fetch_payloads()
            else:
                path = os.path.join(self.task, "layer_weights", f"rank{rank}.pt")
                payloads = {rank: _torch().load(path, map_location="cpu", weights_only=False, mmap=True)}
            for r, payload in payloads.items():
                if r in self._w:        # a rank already read keeps that copy
                    continue
                self._w[r] = flat_weights(payload)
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


def is_count_numerics(numerics):
    """True when an output's error is a count of offending elements (exact or index-set), not err / tol."""
    return numerics.get("max_abs") == 0.0 or bool(numerics.get("index_set"))


class _LoadedBytesLoader(importlib.machinery.SourceFileLoader):
    """F-3: ``ref_stages.py`` executed from the bytes already read (and hashed), never re-read from disk; no
    bytecode cache is read or written (a cached .pyc is keyed by mtime + size, not by these bytes)."""

    def __init__(self, fullname, path, data):
        super().__init__(fullname, path)
        self._data = data

    def get_data(self, path):
        if path == self.path:
            return self._data
        return super().get_data(path)

    def path_stats(self, path):
        raise OSError("F-3: compiled from the loaded bytes")


def _read_bytes(path):
    try:
        with open(path, "rb") as fh:
            return fh.read()
    except OSError:
        return None


def load_contract(contract, loaded=None):
    """``(stages, mod)`` of the contract dir. ``loaded`` (F-3; check-refs / calibrate / fit-params / the S-8
    workers): a dict that gets the sha256 of the bytes actually parsed and executed ({file: sha or None}, the
    :func:`refs_sha` form): each file is read once and those bytes are what is loaded, so the sha is the loaded
    content even when the file changes and changes back around the load. Without ``loaded``: unchanged."""
    contract = os.path.abspath(contract)
    if loaded is None:
        stages = _json(os.path.join(contract, "stages.json"))
    else:
        loaded.clear()
        raw = _read_bytes(os.path.join(contract, "stages.json"))
        loaded["stages.json"] = None if raw is None else hashlib.sha256(raw).hexdigest()
        try:                # what _json does with the file: text mode (locale encoding, universal newlines)
            stages = None if raw is None else json.load(io.TextIOWrapper(io.BytesIO(raw)))
        except ValueError:
            stages = None
    if stages is None:
        raise SystemExit(f"{contract}/stages.json missing or not JSON")
    path = os.path.join(contract, "ref_stages.py")
    if loaded is None:
        if not os.path.isfile(path):
            raise SystemExit(f"{path} missing")
        spec = importlib.util.spec_from_file_location("ref_stages", path)
    else:
        src = _read_bytes(path) if os.path.isfile(path) else None
        loaded["ref_stages.py"] = None if src is None else hashlib.sha256(src).hexdigest()
        if src is None:
            raise SystemExit(f"{path} missing")
        spec = importlib.util.spec_from_file_location("ref_stages", path,
                                                      loader=_LoadedBytesLoader("ref_stages", path, src))
    _lib()
    sys.path.insert(0, contract)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return stages, mod


@contextlib.contextmanager
def isolated_contract(contract, loaded=None):
    """``(stages, mod)`` of a contract dir like :func:`load_contract`, for as long as the ``with`` block runs; on
    exit its ``sys.path`` entry and every module it brought into ``sys.modules`` from that dir are dropped, so the
    next copy of a contract (fit-params evaluates candidate copies one after the other) imports its own siblings.
    ``loaded``: as in :func:`load_contract` (F-3)."""
    contract = os.path.abspath(contract)
    before = set(sys.modules)
    stages, mod = load_contract(contract) if loaded is None else load_contract(contract, loaded=loaded)
    try:
        yield stages, mod
    finally:
        with contextlib.suppress(ValueError):
            sys.path.remove(contract)
        for name in set(sys.modules) - before:
            f = getattr(sys.modules.get(name), "__file__", None) or ""
            if f and os.path.abspath(f).startswith(contract + os.sep):
                sys.modules.pop(name, None)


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
        CI = _sibling("contract_identify")     # by path: stage_scaffold.set_native imported mp_harness first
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


CHECK_PROGRESS_EVERY = 8      # S-11: check-refs prints a progress line every this many steps of a check


def _progress(msg):
    """S-11: one stderr line, flushed (check-refs' stdout is its report; a redirected stderr shows where it is)."""
    print(f"[contract_stage] {msg}", file=sys.stderr, flush=True)


def run_check(S, fn, numerics_of, steps, observe=None, label=None):
    """Run one check over ``steps``; returns ``{cases, max_err, worst, failures, errors}``. ``observe`` (fit-params;
    check-refs' all-reduce evidence): called as ``observe(step, rank, name, captured, ref, numerics, ok, err)`` for
    every compared case; it does not change the result. ``label`` (check-refs, S-11: the check's name): print a
    progress line every :data:`CHECK_PROGRESS_EVERY` steps and the check's seconds to stderr (output only; the
    result is the same)."""
    res = {"cases": 0, "max_err": 0.0, "worst": None, "failures": [], "errors": []}
    t0, steps = time.monotonic(), list(steps)
    for n_done, i in enumerate(steps):
        if label is not None and n_done and not n_done % CHECK_PROGRESS_EVERY:
            _progress(f"check {label}: {n_done}/{len(steps)} steps, {time.monotonic() - t0:.1f} s")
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
    if label is not None:
        _progress(f"check {label} seconds={time.monotonic() - t0:.1f} steps={len(steps)} cases={res['cases']}")
    return res


_ACTIVE_TASK = [None]


def _layer_compare():
    """PORT: the task's own mk_ut/compare.py (KUT merged layer_compare / topk_out / decoder_judge_fix into it)."""
    if _ACTIVE_TASK[0] and os.path.isfile(os.path.join(_ACTIVE_TASK[0], "mk_ut", "compare.py")):
        return _load_task_module(_ACTIVE_TASK[0], "compare")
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
    if _ACTIVE_TASK[0] and os.path.isfile(os.path.join(_ACTIVE_TASK[0], "mk_ut", "compare.py")):
        return _layer_compare()     # PORT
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


# -- dev_t0fix T25b: the judge-fix (decoder_judge_fix) side of LAYER / calibrate / finish ------------------------------
# Reached only from branches gated on ``_t0fix_contract_on()`` (MK_CONTRACT_T0FIX, implied by the option1 profile): under
# the profile off contract_stage runs as before (test_r3_off_same), and run_layer / native_aux / _apply / _margin_run are
# the base functions.


def _steps(S, limit):
    n = S.n_steps
    return list(range(n if not limit else min(n, limit)))


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------

def _fw():
    """tools/frameworks.py (the name registry), imported next to this file."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import frameworks
    return frameworks


def _fx():
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import fw_examples
    return fw_examples


# The server-log lines inspect lists as backend selections: every framework example's INSPECT_BACKEND_LINES
# (examples/<fw>/backend_names_<fw>.py; regexes, case-insensitive).
BACKEND_LINE = re.compile("|".join(p for fw in _fw().REGISTRY
                                   for p in _fx().get(fw, "backend_names", "INSPECT_BACKEND_LINES", ())), re.I)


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
SOURCE_PACKAGES = (*_fw().REGISTRY, "aiter", "aiter_meta", "triton", "torch", "flashinfer", "flydsl")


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


# from: kernel_workflow/layer/scripts/contract_stage.py:check_stage_io:2287 @044c6464 cut: + MKDRAFT3-G2 ``plan`` (stage_io_plan: per stage its steps of the phases it applies to; an input / output of a port that does not apply to the step's phase: an input given is a problem, an output may be None); without a plan unchanged
def check_stage_io(S, stages, stage_io, steps, plan=None, decl=None):
    """``STAGE_IO`` (stage_cases.py) on the CPU: every stage has one; on the first steps and every rank its
    ``inputs`` are tensors named in stages.json and its ``ref`` returns one finite float64 tensor per
    output; along every same-name data edge the consumer's input is the producer's ref output
    (``check_edges``). The native side is the stage smoke's (GPU) to check."""
    torch = _torch()
    problems, per, got = [], {}, {}
    if not isinstance(stage_io, dict):
        return {"problems": ["ref_stages.py defines no STAGE_IO (the stage task dirs are built from it)"], "stages": {},
                "warnings": [], "edges": []}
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
        sp = None
        if plan is not None:                      # MKDRAFT3-G2
            steps, sp = plan.get(sid, ([], {}))
            if not steps:
                bad.append("no captured step of a phase the stage applies to")
        for i in steps:
            try:
                X = {r: dict(io["inputs"](S, i, r)) for r in S.ranks}
                for r, x in X.items():
                    extra = sorted(k for k in x if k not in declared)
                    if extra:
                        bad.append(f"step {i} rank {r}: inputs {extra} are not stages.json inputs of {sid}")
                    if sp is not None:
                        foreign = sorted(k for k in x if k in declared and not port_applies(decl, sid, k, sp[i]))
                        if foreign:
                            bad.append(f"step {i} rank {r}: inputs {foreign} given on a {sp[i]} step, where their "
                                       f"ports do not apply")
                    if not all(torch.is_tensor(v) for v in x.values()):
                        bad.append(f"step {i} rank {r}: a non-tensor input")
                    with torch.no_grad():
                        out = io["ref"](S, i, X if ranks else {r: x}, r)
                    out = list(out) if isinstance(out, (tuple, list)) else [out]
                    onames = [o.get("name") for o in st.get("outputs") or []]
                    # MKDRAFT3-G2: an output whose port does not apply to the step's phase may be None (not compared)
                    live = [sp is None or port_applies(decl, sid, n, sp[i]) for n in onames]
                    if len(out) != n_out:
                        bad.append(f"step {i} rank {r}: ref returned {len(out)} outputs, stages.json lists {n_out}")
                    elif not all(torch.is_tensor(t) and t.dtype == torch.float64 and bool(torch.isfinite(t).all())
                                 for t, lv in zip(out, live) if lv or t is not None):
                        bad.append(f"step {i} rank {r}: ref outputs must be finite float64 tensors")
                    else:
                        got.setdefault(sid, {})[(i, r)] = {
                            "in": x, "out": {n: t for n, t, lv in zip(onames, out, live) if lv}}
                    bad += kv_write_problems(st, io, S, i, X if ranks else {r: x}, r, torch)
            except Exception as exc:  # the agent's code
                bad.append(f"step {i}: {type(exc).__name__}: {exc}")
            if bad:
                break
        per[sid] = {"ok": not bad, "problems": bad[:3]}
        problems += [f"STAGE_IO[{sid!r}] {b}" for b in bad[:3]]
    edge_problems, warnings, edges = check_edges(stages, got)
    return {"problems": problems + edge_problems, "stages": per, "warnings": warnings, "edges": edges}


STAGE_IO_WARN_S = 30.0       # per captured step, all ranks: inputs + ref above this is recomputed by every smoke leg


def stage_io_cost(S, stages, stage_io, steps, clock=None, warn_s=STAGE_IO_WARN_S):
    """dev_t0fix F-11 ``stage-io-cost``: wall seconds of each stage's ``STAGE_IO`` ``inputs`` (every rank) and ``ref``
    on ``steps``, as ``check_stage_io`` calls them. Never a problem: a stage over ``warn_s`` per step is a warning
    (the stage smoke recomputes inputs + ref in every leg, e.g. a whole attention chain per stage)."""
    import time as _time
    clock = clock or _time.monotonic
    try:
        torch = _torch()
        no_grad = torch.no_grad
    except ImportError:
        no_grad = contextlib.nullcontext
    per, warnings = {}, []
    for st in stages:
        sid = st["id"]
        io = (stage_io or {}).get(sid) if isinstance(stage_io, dict) else None
        if not isinstance(io, dict) or not callable(io.get("inputs")) or not callable(io.get("ref")):
            per[sid] = {"seconds": None, "error": "no callable STAGE_IO inputs / ref"}
            continue
        ranks = S.ranks if int(st.get("tp") or 1) > 1 else None
        t_in = t_ref = 0.0
        err = None
        try:
            for i in steps:
                t0 = clock()
                X = {r: dict(io["inputs"](S, i, r)) for r in S.ranks}
                t1 = clock()
                with no_grad():
                    for r, x in X.items():
                        io["ref"](S, i, X if ranks else {r: x}, r)
                t_in, t_ref = t_in + (t1 - t0), t_ref + (clock() - t1)
        except Exception as exc:  # noqa: BLE001  (the agent's code; check-refs reports it)
            err = f"{type(exc).__name__}: {exc}"
        n = max(1, len(steps))
        row = {"seconds": round(t_in + t_ref, 3), "inputs_s": round(t_in, 3), "ref_s": round(t_ref, 3),
               "per_step_s": round((t_in + t_ref) / n, 3)}
        if err:
            row["error"] = err
        per[sid] = row
        if row["per_step_s"] > warn_s:
            warnings.append(f"STAGE_IO[{sid!r}] inputs + ref take {row['per_step_s']:.1f} s per captured step "
                            f"(> {warn_s:g} s): every smoke leg recomputes them; compute a cut point from the "
                            "capture (S.boundary) or the producer's own stage function, not the whole chain")
    return {"stages": per, "warnings": warnings, "steps": list(steps)}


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


def _sha_brief(sha):
    return {f: (v or "none")[:12] for f, v in (sha or {}).items()}


def refs_changed_problem(cmd, sha0, sha1):
    """F-3 (TOCTOU): the problem when ``ref_stages.py`` / ``stages.json`` are no longer the files ``cmd`` loaded
    (``sha0``, taken before the load), else None. The report then records ``sha0``: what was checked, not what is
    on disk when the report is written (finish compares that with the files it finds)."""
    if sha1 == sha0:
        return None
    return (f"ref_stages.py / stages.json changed while {cmd} ran (checked {_sha_brief(sha0)}, now "
            f"{_sha_brief(sha1)}): re-run {cmd} on the final files")


def _refs_changed_report(contract, problem, sha0, write):
    """check-refs' report when the files changed between the sha and the load: nothing was checked."""
    out = {"ok": False, "problems": [problem], "warnings": [], "checks": {}, "layer": None, "stage_io": None,
           "uncovered": [], "steps": 0, "all_steps": False, "ranks": None, "refs_sha": sha0,
           "oracle_fingerprint": None}
    t0fix_stamp(out)                # phase 2 (absent under off)
    if write:
        _write_json(os.path.join(os.path.abspath(contract), "ref_check.json"), out)
    return out


# F-15: torch factories whose floating result takes torch's DEFAULT dtype when no ``dtype=`` is given. The stage
# harness runs under the model's default dtype (bf16: fw_vllm.py set_default_dtype), check-refs under float32, so
# the same reference line computes different constants there (T25 q_rope_quant 361x in smoke, PASS in check-refs).
REF_DTYPE_FACTORIES = ("tensor", "as_tensor", "scalar_tensor", "full", "arange")
STRICT_LINT_ENV = "MK_CONTRACT_STRICT_LINT"


def _const_value(node, env):
    """The Python number ``node`` evaluates to from literals and the module constants ``env`` (None: unknown)."""
    import ast
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _const_value(node.operand, env)
        return None if v is None else (-v if isinstance(node.op, ast.USub) else +v)
    if isinstance(node, ast.BinOp):
        a, b = _const_value(node.left, env), _const_value(node.right, env)
        if a is None or b is None:
            return None
        ops = {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b, ast.Div: lambda: a / b,
               ast.FloorDiv: lambda: a // b, ast.Mod: lambda: a % b, ast.Pow: lambda: a ** b}
        f = ops.get(type(node.op))
        try:
            v = f() if f is not None and not (isinstance(node.op, ast.Pow) and abs(b) > 1e3) else None
        except (ArithmeticError, ValueError, TypeError):
            return None
        return v if isinstance(v, (int, float)) else None
    if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute)) and not node.keywords \
            and len(node.args) == 1:
        fname = node.func.id if isinstance(node.func, ast.Name) else (
            f"{node.func.value.id}.{node.func.attr}" if isinstance(node.func.value, ast.Name) else "")
        a = node.args[0]
        if fname == "float" and isinstance(a, ast.Constant) and isinstance(a.value, str):
            try:
                return float(a.value)       # float("-inf"), float("nan")
            except ValueError:
                return None
        v = _const_value(a, env)
        if v is None:
            return None
        try:
            if fname == "float":
                return float(v)
            if fname == "math.sqrt":
                return math.sqrt(v)
        except (ArithmeticError, ValueError):
            return None
    return None


def _floating_arg(node, env):
    """True when ``node`` is provably a Python float (or a list / tuple holding one) by :func:`_const_value`."""
    import ast
    if isinstance(node, (ast.List, ast.Tuple)):
        return any(_floating_arg(e, env) for e in node.elts)
    return isinstance(_const_value(node, env), float)


def ref_dtype_lint(contract, source=None):
    """F-15: ``ref_stages.py`` lines that build a floating torch tensor from Python numbers without ``dtype=``
    (``torch.tensor(<float>)``, ``torch.full(size, <float>)``, ``torch.arange(<float>...)``; a module constant
    counts when it is a number expression of literals and earlier constants). Such a constant is float32 in
    check-refs and bf16 in the stage harness. Returns the findings (strings); empty when the file is unreadable.
    Static and conservative: only what is provably floating is reported. ``source``: the bytes check-refs loaded
    (F-3), read from the file when None."""
    import ast
    try:
        if source is None:
            with open(os.path.join(os.path.abspath(contract), "ref_stages.py")) as fh:
                source = fh.read()
        tree = ast.parse(source)
    except (OSError, SyntaxError, ValueError):
        return []
    torch_names = {"torch"}
    env = {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            torch_names |= {a.asname or a.name for a in node.names if a.name == "torch"}
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt, val = node.targets[0], node.value
            pairs = [(tgt, val)] if isinstance(tgt, ast.Name) else list(zip(tgt.elts, val.elts)) \
                if isinstance(tgt, ast.Tuple) and isinstance(val, ast.Tuple) and len(tgt.elts) == len(val.elts) else []
            vals = [(t, _const_value(v, env)) for t, v in pairs]     # IDX_H, IDX_D = 32, 128: both from before
            for t, v in vals:
                if isinstance(t, ast.Name):
                    if v is not None:
                        env[t.id] = v
                    else:
                        env.pop(t.id, None)
    out = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id in torch_names
                and node.func.attr in REF_DTYPE_FACTORIES):
            continue
        if any(k.arg == "dtype" for k in node.keywords) or any(k.arg is None for k in node.keywords):
            continue
        f = node.func.attr
        args = node.args[1:2] if f == "full" else node.args[:3] if f == "arange" else node.args[:1]
        if args and any(_floating_arg(a, env) for a in args):
            out.append(f"ref_stages.py:{node.lineno}: torch.{f}(...) of a Python float without dtype= takes torch's "
                       f"default dtype (float32 in check-refs, the model dtype e.g. bf16 in the stage harness): "
                       f"give it dtype=torch.float64")
    return out


def ref_dtype_lint_split(contract, source=None):
    """``(problems, warnings)`` of :func:`ref_dtype_lint`: warnings with the opt-in ``MK_CONTRACT_T0FIX=1`` (test-green
    round; default: neither); problems only with the opt-in ``MK_CONTRACT_STRICT_LINT=1`` (U-10: making it a problem
    changes what the Contract checks, a user decision)."""
    if os.environ.get(STRICT_LINT_ENV) != "1" and not _t0fix_contract_on():
        return [], []           # test-green round: the warnings are opt-in too (MK_CONTRACT_T0FIX=1); default: none
    found = ref_dtype_lint(contract, source)
    return (found, []) if os.environ.get(STRICT_LINT_ENV) == "1" else ([], found)


# MKDRAFT3-G2: stage / port phase declarations -- byte copies of LA judge/ref_lib.py's (the verdict's rule;
# tests/test_contract_phases.py keeps them identical)

# new: MKDRAFT3-G2
def _phase_tuple(v):
    if not isinstance(v, (list, tuple)) or not v or not all(isinstance(x, str) and x for x in v):
        return None
    return tuple(v)


# new: MKDRAFT3-G2
def phase_decl(stages, stage_io=None):
    """``{sid: {"stage": phases | None, "ports": {name: phases}}}``; ``{}`` when nothing declares a phase."""
    out = {}
    io_all = stage_io if isinstance(stage_io, dict) else {}
    for st in stage_list(stages):
        sid = st.get("id")
        io = io_all.get(sid) if isinstance(io_all.get(sid), dict) else {}
        ports = {p.get("name"): p.get("phases") for p in (st.get("inputs") or []) + (st.get("outputs") or [])
                 if isinstance(p, dict) and "phases" in p}
        if "phases" in st or "phases" in io or ports:
            out[sid] = {"stage": st.get("phases", io.get("phases")), "ports": ports}
    return out


# new: MKDRAFT3-G2
def stage_applies(decl, sid, phase):
    d = (decl or {}).get(sid)
    if phase is None or not d or d.get("stage") is None:
        return True
    return phase in (_phase_tuple(d["stage"]) or ())


# new: MKDRAFT3-G2
def port_applies(decl, sid, name, phase):
    d = (decl or {}).get(sid)
    if phase is None or not d:
        return True
    ph = (d.get("ports") or {}).get(name)
    return ph is None or phase in (_phase_tuple(ph) or ())


# new: MKDRAFT3-G2 (the task's declared phases: meta.phases, else meta.mt.phases, else decode)
def task_phases(meta):
    ph = (meta or {}).get("phases") or ((meta or {}).get("mt") or {}).get("phases") or ["decode"]
    return [str(p) for p in ph]


# new: MKDRAFT3-G2 (== probe.contract_phase_problems) + MKDRAFT3-LFIX B1 (phase_scope_problems: refused on a non-drafter
# task, and on a drafter task where the applying stages would not produce every output / KV pool of a phase)
def phase_decl_problems(stages, stage_io, phases, task_dir=None):
    """Why the phase declarations cannot be used for the task ``task_dir`` declaring ``phases`` ([] = they can; no
    task_dir: refused when anything is declared)."""
    out = []
    decl = phase_decl(stages, stage_io)
    if not decl:
        return out
    task = set(phases or ())
    io_all = stage_io if isinstance(stage_io, dict) else {}
    order = stage_list(stages)
    for st in order:
        sid = st.get("id")
        d = decl.get(sid)
        if not d:
            continue
        io = io_all.get(sid) if isinstance(io_all.get(sid), dict) else {}
        if "phases" in st and "phases" in io and _phase_tuple(st["phases"]) != _phase_tuple(io["phases"]):
            out.append(f"stage {sid}: stages.json phases {st['phases']!r} != STAGE_IO phases {io['phases']!r}")
        sp = None
        if d.get("stage") is not None:
            sp = _phase_tuple(d["stage"])
            if sp is None:
                out.append(f"stage {sid}: phases {d['stage']!r} is not a non-empty list of phase names")
            elif set(sp) - task:
                out.append(f"stage {sid}: phases {list(sp)} name {sorted(set(sp) - task)}, not a phase of the task "
                           f"{sorted(task)}")
        for n, pp in sorted((d.get("ports") or {}).items(), key=lambda x: str(x[0])):
            pl = _phase_tuple(pp)
            if pl is None:
                out.append(f"stage {sid} port {n}: phases {pp!r} is not a non-empty list of phase names")
            elif set(pl) - task:
                out.append(f"stage {sid} port {n}: phases {list(pl)} name {sorted(set(pl) - task)}, not a phase of "
                           f"the task {sorted(task)}")
            elif sp is not None and set(pl) - set(sp):
                out.append(f"stage {sid} port {n}: phases {list(pl)} outside its stage's {list(sp)}")
    if not out:
        for ph in sorted(task):
            if not any(stage_applies(decl, st.get("id"), ph) for st in order if not st.get("replaced_by")):
                out.append(f"no stage applies to the declared phase {ph} (nothing would be judged there)")
    if not out:
        out = phase_scope_problems(stages, stage_io, phases, task_dir, decl)
    return out


# new: MKDRAFT3-LFIX B1 (a phase declaration must never hide work from check-refs / fit-params / the probe)
DRAFT_TASK_PHASES = ("draft_extend", "draft_decode")
DRAFT_MT_SCHEMA = "mk.mt/2"
# the phases of the drafter family's phase-specific ports (DRAFTER_DESIGN 3: seed_out on draft_extend, seed_topk on
# draft_decode; the probe's DRAFT_SEED_OUTPUT / DRAFT_SEED_INPUT). The family schema has no per-port phases field;
# a family entry's own "phases" (a later schema) wins. A family port not named here applies to every phase.
DRAFT_PORT_PHASES = {"seed_out": ("draft_extend",), "seed_topk": ("draft_decode",)}
# family KV pools a phase does not write when facts.draft.seed.reuse is true (draft_decode reuses the extend's seed:
# its indexer does not run, index_k is written by draft_extend only); seed reuse unknown / false: every pool
DRAFT_POOL_SKIP = {"draft_decode": ("index_k",)}
KV_STAGE_KEYS = ("kv", "kv_write", "kv_write_skip", "state_write")


# new: MKDRAFT3-LFIX B1
def phase_scope_problems(stages, stage_io, phases, task, decl=None):
    """Why the stage / port phase declarations would hide work ([] = they do not; [] without any declaration).
    (a) Refused on any task that is not a drafter task (meta.mt.schema mk.mt/2, phases draft_extend / draft_decode
    only). (b) On a drafter task, per task phase P (the effective stage graph, ``name_edges`` data flow):
    a port may be declared away from P only when it is a family port that does not exist on P (seed_out off
    draft_extend, seed_topk off draft_decode: ``absent``); a stage that does not apply to P may feed, on P, only
    ``absent`` ports and may produce a layer output only when it is ``absent``; an applying input reads an applying
    output, or a layer input that exists on P; every phase-specific family output of P is an applying output port of
    that name; when a stage that sees the KV cache does not apply to some phase, every such stage declares
    ``"kv_pools"`` (the family state.kv_pools it writes) and the stages applying to P write every pool P writes.
    No task / meta / family to decide from: refused (fail closed)."""
    io_all = stage_io if isinstance(stage_io, dict) else {}
    decl = phase_decl(stages, io_all) if decl is None else decl
    if not decl:
        return []
    phases = [str(p) for p in (phases or ())]
    meta = _json(os.path.join(task, "meta.json")) if task else None
    if not isinstance(meta, dict):
        return ["stage / port phases: no task meta.json to decide whether the task is a drafter task: refused "
                "(remove the declarations)"]
    mt = meta.get("mt") if isinstance(meta.get("mt"), dict) else {}
    if mt.get("schema") != DRAFT_MT_SCHEMA or not phases or any(p not in DRAFT_TASK_PHASES for p in phases):
        return [f"stage / port phases are accepted on a drafter task only (meta.mt.schema {DRAFT_MT_SCHEMA}, phases "
                f"within {list(DRAFT_TASK_PHASES)}); this task (mt.schema {mt.get('schema')!r}, phases {phases}) "
                f"declares them on stage(s) {sorted(decl)}: refused, remove them (every stage and port is judged on "
                f"every phase)"]
    fam = _json(os.path.join(task, "run", "family.json"))
    if not isinstance(fam, dict) or not isinstance(fam.get("outputs"), list):
        return ["stage / port phases: the task's run/family.json (family outputs / inputs / state.kv_pools) is "
                "missing or unreadable: what each phase must produce cannot be decided: refused"]
    facts = _json(os.path.join(task, "facts", "draft.json"))
    reuse = ((facts.get("seed") if isinstance(facts, dict) else None) or {}).get("reuse")
    if not isinstance(reuse, bool):
        reuse = ((mt.get("draft") or {}).get("seed") or {}).get("reuse") if isinstance(mt.get("draft"), dict) \
            else None
    reuse = reuse if isinstance(reuse, bool) else None
    try:
        order = effective_stages(stages)
    except ValueError as e:
        return [f"stage / port phases: stages.json: {e}: refused"]

    def fam_ph(entry, name):
        if isinstance(entry, dict) and "phases" in entry:
            return _phase_tuple(entry.get("phases"))          # malformed: every phase (stricter)
        return DRAFT_PORT_PHASES.get(name)

    fouts = {o.get("name"): (fam_ph(o, o.get("name")), bool(o.get("optional")))
             for o in fam["outputs"] if isinstance(o, dict) and isinstance(o.get("name"), str)}
    fins = {n: fam_ph(v, n) for n, v in (fam.get("inputs") if isinstance(fam.get("inputs"), dict) else {}).items()}
    fph = dict({n: p for n, p in fins.items()}, **{n: p for n, (p, _) in fouts.items()})
    absent = {P: sorted(n for n, p in fph.items() if p is not None and P not in p) for P in phases}
    pools = {}
    for p in ((fam.get("state") or {}).get("kv_pools") or []) if isinstance(fam.get("state"), dict) else []:
        if isinstance(p, dict) and isinstance(p.get("name"), str):
            pools[p["name"]] = _phase_tuple(p.get("phases")) if "phases" in p else None
    by_id = {st.get("id"): st for st in order}
    ins_of = {sid: [p.get("name") for p in st.get("inputs") or [] if isinstance(p, dict)] for sid, st in by_id.items()}
    outs_of = {sid: [p.get("name") for p in st.get("outputs") or [] if isinstance(p, dict)]
               for sid, st in by_id.items()}
    edges = name_edges(order)
    readers = {}
    for (cid, n), prod in sorted(edges.items(), key=lambda x: (str(x[0]), str(x[1]))):
        readers.setdefault(prod, []).append((cid, n))

    def stage_ph(sid):
        return list(_phase_tuple((decl.get(sid) or {}).get("stage")) or phases)

    def port_ph(sid, n):
        return list(_phase_tuple(((decl.get(sid) or {}).get("ports") or {}).get(n)) or stage_ph(sid))

    out = []
    for sid, st in by_id.items():
        for n in ins_of[sid] + outs_of[sid]:
            if n not in ((decl.get(sid) or {}).get("ports") or {}):
                continue
            for P in phases:
                if stage_applies(decl, sid, P) and not port_applies(decl, sid, n, P) and n not in absent[P]:
                    out.append(f"phase {P}: stage {sid} port {n} is declared for {port_ph(sid, n)} only; on {P} only "
                               f"the family's ports that do not exist there ({absent[P]}) may be declared away (a "
                               f"port declaration must not hide data of a stage that runs)")
    for P in phases:
        gone = {sid for sid in by_id if not stage_applies(decl, sid, P)}
        for sid in by_id:
            if sid in gone:
                for o in outs_of[sid]:
                    rd = readers.get((sid, o), [])
                    if not rd and o not in absent[P]:
                        out.append(f"phase {P}: the layer output {sid}.{o} is not produced (stage {sid} is declared "
                                   f"for {stage_ph(sid)} only); on {P} only the family outputs that do not exist "
                                   f"there ({absent[P]}) may be missing")
                    for cid, n in rd:
                        if cid not in gone and port_applies(decl, cid, n, P):
                            out.append(f"phase {P}: stage {cid} reads {n} from {sid}.{o}, but stage {sid} is "
                                       f"declared for {stage_ph(sid)} only (its work would not be judged on {P})")
                continue
            for n in ins_of[sid]:
                if not port_applies(decl, sid, n, P):
                    continue
                prod = edges.get((sid, n))
                if prod is None and n in absent[P]:
                    out.append(f"phase {P}: stage {sid} reads the layer input {n}, which the family gives on "
                               f"{list(fph.get(n) or ())} only")
                elif prod is not None and prod[0] not in gone and not port_applies(decl, prod[0], prod[1], P):
                    out.append(f"phase {P}: stage {sid} reads {n} from {prod[0]}.{prod[1]}, a port declared for "
                               f"{port_ph(prod[0], prod[1])} only")
        for f, (p, optional) in sorted(fouts.items()):
            if p is None or P not in p or (optional and reuse is False):
                continue
            if not any(f in outs_of[sid] and stage_applies(decl, sid, P) and port_applies(decl, sid, f, P)
                       for sid in by_id):
                out.append(f"phase {P}: no stage that applies to {P} outputs the family output {f} (the family "
                           f"gives it on {list(p)})")
    kv_ids = [sid for sid, st in by_id.items()
              if any(st.get(k) for k in KV_STAGE_KEYS)
              or any((io_all.get(sid) if isinstance(io_all.get(sid), dict) else {}).get(k) for k in KV_STAGE_KEYS)]
    partial = [sid for sid in kv_ids if any(not stage_applies(decl, sid, P) for P in phases)]
    if partial:
        bad = False
        for sid in kv_ids:
            kp = by_id[sid].get("kv_pools")
            if not isinstance(kp, list) or not all(isinstance(x, str) for x in kp) or set(kp) - set(pools):
                bad = True
                out.append(f"stage {sid} sees the KV cache and KV stage(s) {partial} apply to some phases only: "
                           f"every KV stage must declare \"kv_pools\" (the family state.kv_pools it writes, of "
                           f"{sorted(pools)}; [] when it writes none), it has {kp!r}")
        for P in phases if not bad else ():
            want = [n for n, p in sorted(pools.items())
                    if (P in p if p is not None else not (reuse is True and n in DRAFT_POOL_SKIP.get(P, ())))]
            have = {x for sid in kv_ids if stage_applies(decl, sid, P) for x in by_id[sid]["kv_pools"]}
            miss = [n for n in want if n not in have]
            if miss:
                out.append(f"phase {P} writes the KV pool(s) {miss} (family state.kv_pools, seed reuse {reuse}) but "
                           f"no stage that applies to {P} declares writing them (kv_pools)")
    return out


# new: MKDRAFT3-G2 (the phase of every captured step; None when the task records none)
def step_phases(S):
    """``{step index: phase}`` from ``<task>/facts/steps.json``; None without the file / steps."""
    doc = _json(os.path.join(S.task, "facts", "steps.json"))
    rows = (doc or {}).get("steps") if isinstance(doc, dict) else None
    if not rows:
        return None
    out = {}
    for r in rows:
        if isinstance(r, dict) and isinstance(r.get("index"), int) and isinstance(r.get("phase"), str):
            out[r["index"]] = r["phase"]
    return out


# new: MKDRAFT3-G2 (one check of CHECKS on the captured steps its stages apply to)
def phase_check(S, stages, stage_io, ids, run, steps, decl=None, phases=None):
    """``(run, steps, why)`` for a check covering stage ``ids``: unchanged (the same objects) when no declaration
    exists. Else: the check's stages must apply to the same phases (a check mixing an extend-only and an every-phase
    stage cannot be run per step: refused, why); ``steps`` = the captured steps of those phases (a step whose phase
    the task's facts/steps.json does not give: refused); ``run`` wrapped so an output it returns for a port that does
    not apply to the step's phase raises (the check then fails on that step, never ignored)."""
    decl = phase_decl(stages, stage_io) if decl is None else decl
    if not decl:
        return run, steps, None
    phases = phases or task_phases(S.meta)
    bad = phase_decl_problems(stages, stage_io, phases, S.task)       # MKDRAFT3-LFIX B1: refused, never honoured
    if bad:
        return run, [], f"stages.json phases refused: {'; '.join(bad)}"
    sets = {sid: tuple(p for p in phases if stage_applies(decl, sid, p)) for sid in ids}
    if len(set(sets.values())) > 1:
        return run, [], (f"covers stages that apply to different phases {sets}: split the check per phase set "
                         f"(stages.json / STAGE_IO phases)")
    want = set(next(iter(sets.values()))) if sets else set(phases)
    sp = step_phases(S)
    if sp is None:
        return run, [], ("the contract declares stage / port phases but the task has no facts/steps.json phase per "
                         "captured step")
    miss = [i for i in steps if i not in sp]
    if miss:
        return run, [], f"facts/steps.json gives no phase for captured step(s) {miss[:6]}"
    sel = [i for i in steps if sp[i] in want]
    outs = {o.get("name"): sid for st in stage_list(stages) if st.get("id") in ids for o in st.get("outputs") or []
            for sid in [st.get("id")]}

    def phased(S_, i):
        got = list(run(S_, i))
        for item in got:
            name = item[1] if isinstance(item, (tuple, list)) and len(item) == 4 else None
            if name in outs and not port_applies(decl, outs[name], name, sp.get(i)):
                raise ValueError(f"output {name!r} returned on a {sp.get(i)} step, where its port does not apply")
        return got
    return phased, sel, None


# new: MKDRAFT3-G2 (check_stage_io's per-stage view under phase declarations)
def stage_io_plan(S, stages, decl, steps, limit):
    """``{sid: (steps, phase_of)}`` for check_stage_io: per stage, for EVERY phase it applies to, the first ``limit``
    captured steps of that phase (every phase is exercised; two stages sharing a phase share those steps, so their
    data edges are compared); None when nothing is declared (check_stage_io unchanged). Raises ValueError when a
    captured step has no phase in facts/steps.json."""
    if not decl:
        return None
    sp = step_phases(S)
    if sp is None:
        raise ValueError("the contract declares stage / port phases but the task has no facts/steps.json phase per "
                         "captured step")
    miss = [i for i in steps if i not in sp]
    if miss:
        raise ValueError(f"facts/steps.json gives no phase for captured step(s) {miss[:6]}")
    out = {}
    for st in stage_list(stages):
        sid = st.get("id")
        by_ph = {}
        for i in steps:
            if stage_applies(decl, sid, sp[i]) and len(by_ph.setdefault(sp[i], [])) < limit:
                by_ph[sp[i]].append(i)
        out[sid] = (sorted(i for v in by_ph.values() for i in v), sp)
    return out


def cmd_check_refs(task, contract, limit=0, *, session=None, write=True, jobs=1):
    """Every reference against the capture; writes ``C/ref_check.json`` (``write``). ``session``: an open
    :class:`Session` of ``task`` to reuse (fit-params: one weight fetch for the whole run). ``jobs`` > 1 (S-8,
    opt-in, the CLI only): the CHECKS' steps run in that many worker processes (``contract_checkrefs_par.py``) and
    are replayed here in step order through :func:`run_check`; 1 is the serial path unchanged."""
    sha_pre = refs_sha(contract)    # F-3: the files about to be loaded
    L = _lib()
    L.reset_template_reads()
    L.reset_ar_notes()
    sha0 = {}                       # F-3: the sha of the bytes actually loaded; the report records these
    stages, mod = load_contract(contract, loaded=sha0)
    changed_at_load = (refs_changed_problem("check-refs", sha_pre, sha0)
                       or refs_changed_problem("check-refs", sha0, refs_sha(contract)))
    if changed_at_load:
        return _refs_changed_report(contract, changed_at_load, sha0, write)
    lint_problems, lint_warnings = ref_dtype_lint_split(       # F-15: the bytes just loaded (sha0)
        contract, getattr(getattr(mod, "__spec__", None) and mod.__spec__.loader, "_data", None))
    S = session if session is not None else Session(task)
    by_id = {s["id"]: s for s in stage_list(stages)}
    plan, problems = check_plan(stages, mod)
    covered, results = set(), {}
    ev = ArEvidence()
    par = None
    if jobs and int(jobs) > 1 and plan:
        if session is not None:
            raise ValueError("check-refs --jobs > 1 opens its own worker sessions: not with a reused session")
        par = _sibling("contract_checkrefs_par").start(sys.modules[__name__], task, contract, _steps(S, limit),
                                                       int(jobs), sha0, [p[0] for p in plan])
        problems += par.problems
    decl = phase_decl(stages, getattr(mod, "STAGE_IO", None))           # MKDRAFT3-G2 ({} = none: unchanged)
    if decl:
        problems += [f"stages.json phases: {p}" for p in
                     phase_decl_problems(stages, getattr(mod, "STAGE_IO", None), task_phases(S.meta), S.task)]
    try:
        for name, ids, run, numerics_of in plan:
            run, csteps, why = phase_check(S, stages, getattr(mod, "STAGE_IO", None), ids,
                                           run if par is None else par.replay(name, S), _steps(S, limit), decl)
            if why:
                results[name] = {"cases": 0, "max_err": 0.0, "worst": None, "failures": [], "ok": False,
                                 "stages": ids, "errors": [f"check {name}: {why}"]}
                continue
            with L.ar_context(stages, ids):
                r = run_check(S, run, numerics_of, csteps, observe=ev.observer(name), label=name)
            r["stages"] = ids
            results[name] = r
            if r["ok"]:
                covered.update(ids)
    except BaseException:
        if par is not None:
            par.close(kill=True)
        raise
    if par is not None:
        par.close()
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
        t0 = time.monotonic()
        with L.ar_context(stages):
            layer = run_layer(S, mod.LAYER, float(derived), _steps(S, limit))
        _progress(f"check LAYER seconds={time.monotonic() - t0:.1f}")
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
    t0 = time.monotonic()
    with L.ar_context(stages):
        if decl:                                  # MKDRAFT3-G2: per stage its first steps of each of its phases
            try:
                sio_plan = stage_io_plan(S, stages, decl, _steps(S, limit), STAGE_IO_STEPS)
                stage_io = check_stage_io(S, layer_order, getattr(mod, "STAGE_IO", None), [], sio_plan, decl)
            except ValueError as e:
                stage_io = {"problems": [f"STAGE_IO: {e}"], "stages": {}, "warnings": [], "edges": []}
        else:
            stage_io = check_stage_io(S, layer_order, getattr(mod, "STAGE_IO", None),
                                      _steps(S, limit)[:STAGE_IO_STEPS])
    _progress(f"check STAGE_IO seconds={time.monotonic() - t0:.1f}")
    problems += stage_io["problems"]
    tk, tkw = template_keep_problems(contract)
    problems += tk
    binding, bw = template_binding(contract, stages, L.template_reads())
    bw = bw + ar_binding_warnings(L.ar_notes(), stages) + ar_order_warnings(stages)
    problems += lint_problems
    changed_at_end = refs_changed_problem("check-refs", sha0, refs_sha(contract))
    if changed_at_end:
        problems.append(changed_at_end)
    out = {"ok": not problems, "problems": problems, "warnings": stage_io["warnings"] + tkw + bw + lint_warnings,
           "checks": results, "layer": layer, "stage_io": stage_io,
           "uncovered": uncovered, "steps": len(_steps(S, limit)), "all_steps": len(_steps(S, limit)) == S.n_steps,
           "ranks": S.tp, "refs_sha": sha0, "oracle_fingerprint": oracle_fingerprint(S.task)}
    if binding is not None:
        out["template_binding"] = binding           # a record (fit-params' binding); never a problem
    if ar_stage_ids(stages):
        out["ar_evidence"] = ev.record(stages)       # W4.3: a record (fit-params auto reads it); never ok / tol
    opt = opt_in_record(jobs)       # optin_seal (B1 / B2): the switches in effect, read after the refs ran
    if opt:
        out["opt_in"] = opt         # absent when none is set (the 846c49f7 report); finish refuses unapproved ones
    t0fix_stamp(out)                # phase 2: the t0fix profile it ran under (absent under off)
    if write:
        _write_json(os.path.join(os.path.abspath(contract), "ref_check.json"), out)
    return out


def _t0fix_profile():
    """phase 2 (PLAN D1): the sibling t0fix_profile module, or None in a copy of this file without it (a pinned
    _native/<v>/contract_stage.py in a pool rank: the raw environment is read there, and the smoke passes every
    implied switch explicitly to its legs -- stage_scaffold._lock_cmd / smoke_speed_env)."""
    try:
        return _sibling("t0fix_profile")
    except ImportError:
        return None


def _t0fix_get(name):
    """The effective value of one switch variable under the t0fix profile (the raw value without the module)."""
    tp = _t0fix_profile()
    return os.environ.get(name) if tp is None else tp.get(name, os.environ)


def t0fix_stamp(out):
    """phase 2: the ``t0fix_profile`` record into a tool report (absent under profile off: the 846c49f7 file)."""
    tp = _t0fix_profile()
    return out if tp is None else tp.stamp(out)


def opt_in_record(jobs=1):
    """dev_t0fix optin_seal: the ``opt_in`` record of a check-refs / calibrate report (contract_opt_in.tool_record:
    every verdict-changing switch set in this process, jobs > 1); {} when none is."""
    try:
        return _sibling("contract_opt_in").tool_record(os.environ, jobs)
    except ImportError:             # PORT: not carried (opt-in seals retired by cold verify)
        return {}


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


BACKUP_DIR = "_calibrate_backup"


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
    if os.path.isfile(os.path.join(task, "verdict", "ut.json")):
        return False    # MKE2E T03/T19: a Module A frozen task is never written (the cold UT upstream check refuses it)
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


DRAFT_STAGES = "draft_stages.json"
# O2: the untouched ref_stages.py of the draft (contract_draft.DRAFT_REF)
DRAFT_REF = "draft_ref_stages.py"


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
        fw = (req.get("backend") or "").rpartition("/")[0] or _fw().DEFAULT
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
        return ST._resolve(dict(req or {}), (req.get("backend") or "").rpartition("/")[0] or _fw().DEFAULT)[2]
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


# dev_t0fix test-green round: the Contract-side records that are not tool-bug fixes are OPT-IN, MK_CONTRACT_T0FIX=1
# (layer_author passes it to its finish runner with args.contract_proto_fixes): the F-27 gate report (finish.json
# ``gate_report`` + its warnings, kv_write_skip warnings) and the dry-calibrate wording. Unset: 846c49f7's finish.json /
# brief / calibrate line. F-6 (a live marker is a finish problem: stricter) and F-3 (TOCTOU) stay on.
T0FIX_CONTRACT_ENV = "MK_CONTRACT_T0FIX"      # read per call (exactly "1"), never at import


def _t0fix_contract_on():
    """MK_CONTRACT_T0FIX == "1" through the t0fix profile (phase 2: implied by MK_T0FIX_PROFILE=option1, the default;
    an explicit value wins; profile off = 846c49f7's raw read)."""
    return _t0fix_get(T0FIX_CONTRACT_ENV) == "1"


def _stage_io_cost_cli(a):
    """``stage-io-cost`` (dev_t0fix F-11): read-only, nothing of the Contract is written."""
    stages, mod = load_contract(a.contract)
    try:
        order = effective_stages(stages)
    except ValueError:
        order = stage_list(stages)
    S = Session(a.task)
    L = _lib()
    with L.ar_context(stages):
        r = stage_io_cost(S, order, getattr(mod, "STAGE_IO", None), _steps(S, a.steps))
    print(json.dumps(r, indent=1))
    for w in r["warnings"]:
        print(f"[contract_stage] WARNING {w}", file=sys.stderr)
    return 0


# the judge's verbs (MKSLIM WP-D2b: their OLD bodies were removed here; the verdict is LA/judge, cold_verify.py)
JUDGE_VERBS = {"calibrate": "calibrate is the judge's (tol_rule.calibrate inside cold_verify)",
               "finish": "finish is the judge's (contract_finish inside cold_verify)",
               "running-jobs": "no job markers: the cold verify ignores process state",
               "budget": "budget hints are retired (S-8)"}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in JUDGE_VERBS:
        print(f"contract_stage: {argv[0]} refused: {JUDGE_VERBS[argv[0]]}; self-check with "
              f"`contract_tool.py dry --work W --task T`")
        return 2
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inspect")
    p.add_argument("--task", required=True)
    q = sub.add_parser("check-refs")
    q.add_argument("--task", required=True)
    q.add_argument("--contract", required=True, help="dir with stages.json and ref_stages.py")
    q.add_argument("--steps", type=int, default=0, help="first N captured steps only (default all)")
    q.add_argument("--jobs", type=int, default=1,
                   help="S-8 (opt-in): run the CHECKS' steps in this many worker processes (each its own "
                        "Session: K x the weights and capture in memory) and replay them here in step "
                        "order; the report is the serial one's. Default 1: the serial path")
    q.add_argument("--force", action="store_true", help="(accepted, no effect: the deadline gate is retired)")
    n = sub.add_parser("native-sources", help=f"check C/{NATIVE_SOURCES}; NATIVE_SOURCES: PASS|FAIL")
    n.add_argument("--contract", required=True)
    fp = sub.add_parser("fit-params", help="fit the template stages' op_params from the Freeze capture (V2); "
                                           "CONTRACT_FIT: PASS|UNCOVERED|FAIL")
    fp.add_argument("--task", required=True)
    fp.add_argument("--contract", required=True)
    fp.add_argument("--force", action="store_true",
                    help="start even when MK_CONTRACT_DEADLINE (opt-in) says it cannot end in time (recorded)")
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
    d.add_argument("--framework", default="", help="a frameworks.py registry name (default: the task's meta.framework.name)")
    i = sub.add_parser("identify", help="W2: run-local re-identification of what the draft could not map; writes "
                                        "only C/run_aliases.json and C/identify_report.json (never knowledge/)")
    i.add_argument("--task", required=True)
    i.add_argument("--contract", required=True)
    i.add_argument("--framework-src", default="", help="the framework source to probe (a checkout or the package "
                                                       "dir); default: the installed package")
    i.add_argument("--framework", default="", help="a frameworks.py registry name (default: the task's meta.framework.name)")
    sc = sub.add_parser("stage-io-cost", help="read-only, CPU: wall seconds of every STAGE_IO inputs + ref")
    sc.add_argument("--task", required=True)
    sc.add_argument("--contract", required=True)
    sc.add_argument("--steps", type=int, default=STAGE_IO_STEPS, help=f"first N captured steps (default {STAGE_IO_STEPS})")
    a = ap.parse_args(argv)
    if a.cmd == "stage-io-cost":
        return _stage_io_cost_cli(a)
    return _main(a)


def _main(a):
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
        r = CD.draft(a.task, out, check_refs=a.check_refs, steps=a.steps) if fw == frameworks.DEFAULT else \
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
    if a.cmd == "inspect":
        print(json.dumps(cmd_inspect(a.task), indent=1, default=str))
        return 0
    if a.cmd == "check-refs":
        r = cmd_check_refs(a.task, a.contract, a.steps, jobs=a.jobs)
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
    raise SystemExit(f"contract_stage: unknown command {a.cmd}")

if __name__ == "__main__":
    sys.exit(main())
