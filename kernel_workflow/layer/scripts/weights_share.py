#!/usr/bin/env python3
"""Layer L's checkpoint weights held in GPU memory for a stage smoke (D), handed to every pool rank by HIP IPC.

A prefix (UT-lite, input_source prefix) layer task has no ``layer_weights/``: every rank of every RankPool builds a
truncated model from the pruned checkpoint just to read layer L (``prefix_live.weights_for``: init + load + the
framework's post-processing). A stage smoke opens ~3 pools per leg and 2-4 legs per stage, all of them on the same
layer and TP group. ``stage_scaffold.py smoke`` (``--share-weights``, the default for a TP>1 layer) therefore starts
ONE holder per smoke, inside its lease of the TP group:

  holder   ``python3 weights_share.py serve --task LAYER_TASK --name NAME --ctl DIR`` on every rank of the group
           (the pool ranks' own env: mp_harness._leg_env), the distributed runtime as LayerEnv.build sets it up
           (the layer task's ``prefix_live.runtime_init``), then ``prefix_live.weights_for`` ONCE -- the very
           call every pool rank would make. Its tensors are copied into one hipMalloc buffer (byte for byte,
           every storage whole, so views keep their offset and strides), the vehicle is freed, and the rank
           listens on the abstract unix socket ``\\0NAME.r<rank>`` (no file). It never computes with them.
  client   a pool rank whose env has ``MK_WEIGHTS_SHARE=NAME`` (stage_cases.py installs ``install`` on the layer
           task's prefix_live as LayerEnv.build loads it): computes the cache key of what it would build, asks
           the holder of its rank, and only when the keys are equal opens the buffer (hipIpcOpenMemHandle) and
           copies every storage into its OWN fresh device tensors, closes the handle and hands that payload to
           ``restore_layer_weights`` exactly as the vehicle's would be. Any miss (no holder, key mismatch, IPC
           failure) falls back to the original ``weights_for``: the vehicle, as before.

The weights never touch a file: no .pt / npy / safetensors, no /dev/shm or tmpfs file, nothing in the task. The
checkpoint stays the only source. The key (``key_detail``) holds the pruned checkpoint's path, its index /
config sha256 and every shard's size + mtime, the task's checkpoint pin (facts/checkpoint.json), layer, kept layers,
TP size and rank, target class, the regime's engine args and env, the live VLLM_ROCM_* / VLLM_USE_* / AITER_* env,
the sha256 of the layer task's prefix_live.py / layer_capture.py / prune_checkpoint.py, prefix_live.VERSION, the
framework versions and GPU arch: any difference is a miss, the rank rebuilds. The holder keeps its buffer read-only
(nothing writes it after the pack; its sha256 is taken at publish and again at exit and both go into the smoke's
report). ``MK_WEIGHTS_SHARE_AUDIT=1``: every client ALSO builds the vehicle and compares the two payloads byte for
byte (names, dtype, shape, stride, offset, bytes; ctor record and index) -- the A/B evidence, not for production.
``MK_WEIGHTS_SHARE_REPORT=DIR``: every client writes DIR/<pid>.json (state, key, seconds, audit; no tensor).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
import pickle
import signal
import socket
import struct
import sys
import threading
import time

SCHEMA = "1"
ENV = "MK_WEIGHTS_SHARE"
REPORT_ENV = "MK_WEIGHTS_SHARE_REPORT"
AUDIT_ENV = "MK_WEIGHTS_SHARE_AUDIT"
ENV_PREFIXES = ("VLLM_ROCM_", "VLLM_USE_", "AITER_")
CODE_FILES = ("prefix_live.py", "layer_capture.py", "prune_checkpoint.py")
ALIGN = 512
CONNECT_TIMEOUT_S = 30.0
_FAILED = []          # this process already missed once: never ask again


# ---------------------------------------------------------------------------------------------------------------
# the key
# ---------------------------------------------------------------------------------------------------------------

def _sha_file(path):
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for blk in iter(lambda: fh.read(1 << 20), b""):
                h.update(blk)
        return h.hexdigest()
    except OSError:
        return None


def checkpoint_identity(model_dir):
    """The pruned checkpoint as a key: its real path, index / config sha256 and every shard's size and mtime
    (the shards are symlinks into the source model: stat follows them)."""
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    shards = {}
    try:
        with open(index_path) as fh:
            wm = (json.load(fh) or {}).get("weight_map") or {}
        for f in sorted(set(wm.values())):
            try:
                st = os.stat(os.path.join(model_dir, f))
                shards[f] = [st.st_size, st.st_mtime_ns]
            except OSError:
                shards[f] = None
    except (OSError, ValueError):
        shards = None
    return {"path": os.path.realpath(model_dir), "index": _sha_file(index_path),
            "config": _sha_file(os.path.join(model_dir, "config.json")), "shards": shards}


# vLLM internals read here (format: framework_reads.py; resolved in the installed vLLM by tests/test_vllm_reads.py).
VLLM_READS = {"vllm": ["__version__"]}


def _framework():
    out = {}
    try:
        import torch
        out.update(torch=torch.__version__, hip=getattr(torch.version, "hip", None))
        if torch.cuda.is_available():
            out["arch"] = getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), "gcnArchName", None)
    except Exception:  # noqa: BLE001
        pass
    try:
        import vllm
        out["vllm"] = getattr(vllm, "__version__", None)
    except Exception:  # noqa: BLE001
        pass
    return out


def key_detail(lmeta, task_dir, model_dir, k, world, rank, *, layer=None, target=None, pl_version=None,
               environ=None, framework=None):
    """Everything the payload of (task, rank) is a function of; equal details <=> the holder's payload is the one this
    rank would build."""
    env = os.environ if environ is None else environ
    regime = lmeta.get("regime") or {}
    renv = regime.get("env") or regime.get("deploy_env") or {}
    names = sorted({n for n in env if n.startswith(ENV_PREFIXES)} | set(renv if isinstance(renv, dict) else ()))
    return {"schema": SCHEMA, "checkpoint": checkpoint_identity(model_dir), "keep_layers": int(k),
            "layer": layer if layer is not None else lmeta.get("representative_index"),
            "target": target if target is not None else lmeta.get("target_callable"),
            "world": int(world), "rank": int(rank),
            "engine": regime.get("engine"), "regime_env": renv,
            "env": {n: env.get(n) for n in names},
            "pin": _sha_file(os.path.join(task_dir, "facts", "checkpoint.json")),
            "code": {f: _sha_file(os.path.join(task_dir, f)) for f in CODE_FILES},
            "prefix_live": pl_version, "framework": _framework() if framework is None else framework}


def key_of(detail):
    return hashlib.sha256(json.dumps(detail, sort_keys=True, default=str).encode()).hexdigest()


def key_diff(a, b):
    """The top-level fields two details differ in (for the miss report)."""
    return sorted(k for k in set(a or {}) | set(b or {}) if (a or {}).get(k) != (b or {}).get(k))


def _detail_for(pl, lmeta, task_dir, rank, world):
    model_dir, k = pl._pinned_model(lmeta, task_dir)     # the pin check weights_for itself makes first
    layer = pl.layer_of(lmeta) if hasattr(pl, "layer_of") else None
    target = pl.target_of(lmeta) if hasattr(pl, "target_of") else None
    return key_detail(lmeta, task_dir, model_dir, k, world, rank, layer=layer, target=target,
                      pl_version=getattr(pl, "VERSION", None))


# ---------------------------------------------------------------------------------------------------------------
# HIP (the process's own runtime: the libamdhip64 torch already loaded)
# ---------------------------------------------------------------------------------------------------------------

class _Handle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_char * 64)]


_HIP = []
D2D, D2H = 3, 2


def hip():
    if _HIP:
        return _HIP[0]
    import torch
    torch.cuda.init()
    path = None
    with open("/proc/self/maps") as fh:
        for ln in fh:
            if "libamdhip64.so" in ln:
                path = ln.split()[-1]
                break
    lib = ctypes.CDLL(path or "libamdhip64.so")
    lib.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.hipFree.argtypes = [ctypes.c_void_p]
    lib.hipMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.hipIpcGetMemHandle.argtypes = [ctypes.POINTER(_Handle), ctypes.c_void_p]
    lib.hipIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), _Handle, ctypes.c_uint]
    lib.hipIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
    lib.hipGetErrorString.restype = ctypes.c_char_p
    _HIP.append(lib)
    return lib


def _check(rc, what):
    if rc != 0:
        msg = hip().hipGetErrorString(rc)
        raise RuntimeError(f"{what}: hip error {rc} ({msg.decode() if msg else '?'})")


def _host_sha(ptr, total):
    """sha256 of ``total`` device bytes at ``ptr`` (through host memory, never a file)."""
    h = hashlib.sha256()
    step = 256 << 20
    buf = ctypes.create_string_buffer(min(step, max(total, 1)))
    off = 0
    while off < total:
        n = min(step, total - off)
        _check(hip().hipMemcpy(ctypes.cast(buf, ctypes.c_void_p), ctypes.c_void_p(ptr + off), n, D2H),
               "hipMemcpy D2H")
        h.update(buf.raw[:n])
        off += n
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------
# pack (holder) / unpack (client)
# ---------------------------------------------------------------------------------------------------------------

def _walk(obj, path=()):
    """(path, tensor) of every tensor in a payload (dicts nested by kind)."""
    import torch
    if isinstance(obj, torch.Tensor):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, path + (k,))


def _strip(obj):
    """The payload with every tensor replaced by None (the non-tensor rest is pickled as is)."""
    import torch
    if isinstance(obj, torch.Tensor):
        return None
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items()}
    return obj


def pack(payload):
    """Copy every device storage the payload's tensors live in into ONE hipMalloc buffer. Returns (ptr, total,
    storages [[offset, nbytes, device]], entries [[path, storage idx | None, dtype, shape, stride, storage_offset]],
    cpu {path: tensor}, rest)."""
    import torch
    torch.cuda.synchronize()
    storages, by_key, entries, cpu = [], {}, [], {}
    total = 0
    for path, t in _walk(payload):
        if t.device.type != "cuda":
            cpu[path] = t
            entries.append([list(path), None, str(t.dtype), list(t.shape), list(t.stride()), t.storage_offset()])
            continue
        st = t.untyped_storage()
        sk = (st.data_ptr(), st.nbytes(), t.device.index)
        if sk not in by_key:
            by_key[sk] = len(storages)
            storages.append([total, st.nbytes(), t.device.index, st.data_ptr()])
            total += (st.nbytes() + ALIGN - 1) // ALIGN * ALIGN
        entries.append([list(path), by_key[sk], str(t.dtype), list(t.shape), list(t.stride()), t.storage_offset()])
    ptr = ctypes.c_void_p()
    _check(hip().hipMalloc(ctypes.byref(ptr), max(total, ALIGN)), "hipMalloc")
    for off, nbytes, _dev, src in storages:
        if nbytes:
            _check(hip().hipMemcpy(ctypes.c_void_p(ptr.value + off), ctypes.c_void_p(src), nbytes, D2D), "hipMemcpy")
    storages = [s[:3] for s in storages]
    return ptr.value, total, storages, entries, cpu, _strip(payload)


def _dtype(name):
    import torch
    return getattr(torch, str(name).replace("torch.", ""))


def unpack(reply, device):
    """The payload rebuilt in this process's OWN device memory from the holder's buffer (opened, copied, closed)."""
    import torch
    lib = hip()
    torch.cuda.synchronize(device)
    remote = ctypes.c_void_p()
    _check(lib.hipIpcOpenMemHandle(ctypes.byref(remote), _Handle.from_buffer_copy(reply["handle"]), 1),
           "hipIpcOpenMemHandle")
    try:
        bases = []
        for off, nbytes, _dev in reply["storages"]:
            b = torch.empty(nbytes, dtype=torch.uint8, device=device)
            if nbytes:
                _check(lib.hipMemcpy(ctypes.c_void_p(b.data_ptr()), ctypes.c_void_p(remote.value + off), nbytes,
                                     D2D), "hipMemcpy")
            bases.append(b)
        torch.cuda.synchronize(device)
    finally:
        _check(lib.hipIpcCloseMemHandle(remote), "hipIpcCloseMemHandle")
    payload = reply["rest"]
    for path, sidx, dt, shape, stride, soff in reply["entries"]:
        if sidx is None:
            t = reply["cpu"][tuple(path)]
        else:
            t = torch.empty(0, dtype=_dtype(dt), device=device)
            t.set_(bases[sidx].untyped_storage(), soff, shape, stride)
        d = payload
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = t
    return payload


def _bytes(t):
    import torch
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


def compare_payloads(a, b):
    """Problems between two payloads (names, dtype, shape, stride, storage offset, bytes); [] = identical."""
    import torch
    pa, pb = dict(_walk(a)), dict(_walk(b))
    probs = [f"only in shared: {'/'.join(map(str, p))}" for p in pa if p not in pb]
    probs += [f"only in rebuilt: {'/'.join(map(str, p))}" for p in pb if p not in pa]
    for p in pa:
        if p not in pb:
            continue
        x, y = pa[p], pb[p]
        name = "/".join(map(str, p))
        if (x.dtype, tuple(x.shape), tuple(x.stride()), x.storage_offset()) != \
                (y.dtype, tuple(y.shape), tuple(y.stride()), y.storage_offset()):
            probs.append(f"{name}: layout {x.dtype} {tuple(x.shape)} {tuple(x.stride())} {x.storage_offset()} vs "
                         f"{y.dtype} {tuple(y.shape)} {tuple(y.stride())} {y.storage_offset()}")
        elif not torch.equal(_bytes(x).to(y.device), _bytes(y)):
            probs.append(f"{name}: bytes differ")
    if _strip(a) != _strip(b):
        probs.append("non-tensor payload fields differ")
    return probs


# ---------------------------------------------------------------------------------------------------------------
# wire: length-prefixed pickle frames on an abstract unix socket
# ---------------------------------------------------------------------------------------------------------------

def address(name, rank):
    return "\0" + f"{name}.r{int(rank)}"


def _send(sock, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("!Q", len(data)) + data)


def _recv(sock):
    head = b""
    while len(head) < 8:
        chunk = sock.recv(8 - len(head))
        if not chunk:
            raise ConnectionError("holder closed the connection")
        head += chunk
    n = struct.unpack("!Q", head)[0]
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(1 << 20, n - len(buf)))
        if not chunk:
            raise ConnectionError("holder closed the connection")
        buf += chunk
    return pickle.loads(bytes(buf))


def ask(name, rank, request, timeout=CONNECT_TIMEOUT_S):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(address(name, rank))
        _send(s, request)
        return _recv(s)


# ---------------------------------------------------------------------------------------------------------------
# client
# ---------------------------------------------------------------------------------------------------------------

def _report(rec):
    d = os.environ.get(REPORT_ENV)
    if not d:
        return
    try:
        os.makedirs(d, exist_ok=True)
        tmp = os.path.join(d, f".{os.getpid()}.tmp")
        with open(tmp, "w") as fh:
            json.dump(rec, fh, default=str)
        os.replace(tmp, os.path.join(d, f"{os.getpid()}.json"))
    except OSError:
        pass


def fetch(pl, lmeta, device, task_dir, orig_weights_for=None):
    """(payload, ctor, index, info) from the holder of this rank, or None (a miss: the caller builds the vehicle)."""
    name = os.environ.get(ENV, "").strip()
    if not name or _FAILED:
        return None
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    rec = {"rank": rank, "pid": os.getpid(), "task": task_dir, "name": name}
    t0 = time.monotonic()
    try:
        detail = _detail_for(pl, lmeta, task_dir, rank, world)
        key = key_of(detail)
        rec["key"] = key
        reply = ask(name, rank, {"rank": rank, "key": key})
        if not reply.get("ok"):
            raise RuntimeError(f"holder: {reply.get('error')}")
        if reply.get("key") != key:
            rec.update(state="miss", why="key mismatch", fields=key_diff(detail, reply.get("detail")))
            _FAILED.append(1)
            _report(rec)
            return None
        t1 = time.monotonic()
        payload = unpack(reply, device)
        info = dict(reply.get("info") or {})
        rec.update(state="hit", seconds={"key": round(t1 - t0, 3), "copy": round(time.monotonic() - t1, 3)},
                   nbytes=reply.get("total"), holder_sha=reply.get("sha"))
        info["weights_share"] = {"state": "hit", "key": key, "seconds": rec["seconds"]}
        out = (payload, reply.get("ctor"), reply.get("index"), info)
        if os.environ.get(AUDIT_ENV) == "1" and orig_weights_for is not None:
            ta = time.monotonic()
            p2, c2, i2, _ = orig_weights_for(lmeta, device, task=task_dir)
            probs = compare_payloads(payload, p2)
            if json.dumps(c2, sort_keys=True, default=str) != json.dumps(reply.get("ctor"), sort_keys=True, default=str):
                probs.append("ctor record differs")
            if json.dumps(i2, sort_keys=True, default=str) != json.dumps(reply.get("index"), sort_keys=True, default=str):
                probs.append("index differs")
            rec["audit"] = {"identical": not probs, "problems": probs[:20], "tensors": len(dict(_walk(p2))),
                            "seconds": round(time.monotonic() - ta, 2)}
            del p2
        _report(rec)
        return out
    except Exception as exc:  # noqa: BLE001  (any miss falls back to the vehicle)
        rec.update(state="miss", why=f"{type(exc).__name__}: {str(exc)[:300]}")
        _FAILED.append(1)
        _report(rec)
        return None


def install(pl, task_dir):
    """Route the layer task's ``prefix_live.weights_for`` through the holder; the original stays the fallback.
    Returns ``pl``."""
    if getattr(pl, "_mk_weights_share", False):
        return pl
    orig_wf = pl.weights_for

    def weights_for(meta, device, task=None):
        got = fetch(pl, meta, device, task or task_dir, orig_wf)
        return got if got is not None else orig_wf(meta, device, task=task)

    pl.weights_for = weights_for
    pl._mk_weights_share = True
    return pl


def wrap_loader(load):
    """``cases_vllm._load`` with the layer task's prefix_live routed through the holder (``install``)."""
    if getattr(load, "_mk_weights_share", False):
        return load

    def _load(task_dir, name):
        mod = load(task_dir, name)
        if name == "prefix_live" and hasattr(mod, "weights_for"):
            install(mod, task_dir)
        return mod

    _load._mk_weights_share = True
    return _load


# ---------------------------------------------------------------------------------------------------------------
# holder
# ---------------------------------------------------------------------------------------------------------------

def _load_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_json(path, obj):
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, default=str)
    os.replace(tmp, path)


def _die_with_parent():
    ppid = os.environ.get("MK_PARENT_PID")
    if not ppid or not sys.platform.startswith("linux"):
        return
    ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL)   # PR_SET_PDEATHSIG
    if os.getppid() != int(ppid):
        os._exit(1)


def serve(task_dir, name, ctl):
    _die_with_parent()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    task_dir = os.path.abspath(task_dir)
    times = {}
    t0 = time.monotonic()
    import torch
    with open(os.path.join(task_dir, "meta.json")) as fh:
        lmeta = json.load(fh)
    pl = _load_file(os.path.join(task_dir, "prefix_live.py"), "_ws_prefix_live")
    if not hasattr(pl, "runtime_init"):
        raise RuntimeError(f"{task_dir}/prefix_live.py has no runtime_init: no holder for this task")
    _cfg, _ctx, device = pl.runtime_init(lmeta, rank, world)
    times["runtime_init"] = round(time.monotonic() - t0, 2)
    t1 = time.monotonic()
    detail = _detail_for(pl, lmeta, task_dir, rank, world)
    key = key_of(detail)
    payload, ctor, index, info = pl.weights_for(lmeta, device, task=task_dir)
    times["weights_for"] = round(time.monotonic() - t1, 2)
    t2 = time.monotonic()
    ptr, total, storages, entries, cpu, rest = pack(payload)
    del payload
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    handle = _Handle()
    _check(hip().hipIpcGetMemHandle(ctypes.byref(handle), ctypes.c_void_p(ptr)), "hipIpcGetMemHandle")
    sha = _host_sha(ptr, total)
    times["pack"] = round(time.monotonic() - t2, 2)
    reply = {"ok": True, "key": key, "detail": detail, "handle": bytes(handle), "total": total,
             "storages": storages, "entries": entries, "cpu": cpu, "rest": rest, "ctor": ctor,
             "index": index, "info": info, "sha": sha}
    served = [0]
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(address(name, rank))
    srv.listen(64)

    def loop():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            with conn:
                try:
                    conn.settimeout(CONNECT_TIMEOUT_S)
                    _recv(conn)
                    _send(conn, reply)
                    served[0] += 1
                except Exception:  # noqa: BLE001  (one bad client never stops the holder)
                    pass

    threading.Thread(target=loop, daemon=True).start()
    _write_json(os.path.join(ctl, f"rank{rank}.ready.json"),
                {"rank": rank, "pid": os.getpid(), "key": key, "nbytes": total, "tensors": len(entries),
                 "storages": len(storages), "sha256": sha, "seconds": times,
                 "torch_reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2),
                 "vehicle_seconds": (info or {}).get("seconds")})
    for line in sys.stdin:          # one line "exit" (or EOF): stop
        if line.strip() == "exit":
            break
    try:
        srv.close()
    except OSError:
        pass
    end = _host_sha(ptr, total)
    _write_json(os.path.join(ctl, f"rank{rank}.exit.json"),
                {"rank": rank, "served": served[0], "sha256_publish": sha, "sha256_exit": end,
                 "unchanged": end == sha})
    hip().hipFree(ctypes.c_void_p(ptr))
    sys.stdout.flush()
    os._exit(0)     # no distributed teardown: the group only existed to build the payload


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--task", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--ctl", required=True)
    a = ap.parse_args(argv)
    try:
        serve(a.task, a.name, a.ctl)
    except Exception as exc:  # noqa: BLE001
        rank = os.environ.get("RANK", "0")
        _write_json(os.path.join(a.ctl, f"rank{rank}.failed.json"),
                    {"rank": rank, "error": f"{type(exc).__name__}: {str(exc)[:2000]}"})
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
