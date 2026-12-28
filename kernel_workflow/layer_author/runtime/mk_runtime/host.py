"""Host side of the monokernel runtime: control regions and peer buffers over IPC.

One ``PeerGroup`` per TP group and process. It allocates this rank's control
region (uncached, zeroed) plus any number of named data buffers, exchanges IPC
handles with every peer through ``torch.distributed`` (CPU objects only), and
exposes device arrays of peer addresses in rank order for kernels to index.

Allocation happens once, at model load, before the framework sizes its KV
cache; nothing here allocates on the decode path, so captured graphs stay valid.

Handle hygiene (W5): a ``PeerGroup`` whose constructor fails closes what it already opened (the peers' IPC
mappings) and frees its control region before the exception propagates. Every constructed group is in a
module registry until ``close()``: ``mark()`` / ``groups_since(mark)`` / ``close_since(mark)`` let a caller
(``mk_runtime.guard``: an adapter init that fails or is refused after it built a group it never stored) close
exactly the groups the current thread created after a mark -- the registry holds them (strong references), so a
group that went out of scope in a failed init is still reachable to close. ``live_groups()`` lists them;
``registry_ids()`` are the ids of the registry's own containers (the guard's "is it still held?" walk ignores them).
A closed group is poisoned: ``region`` raises and ``region_ptrs`` / ``buffer_ptrs`` / ``region_ptrs_dev`` /
``buffer_ptrs_dev`` become ``_Closed`` stand-ins whose use raises in Python, so a stale reference (a module-level
cache) fails before a launch instead of handing a kernel a freed region and unmapped peer addresses.
"""

from __future__ import annotations

import ctypes
import itertools
import threading
from typing import Dict, List, Optional

import torch
import torch.distributed as dist

from . import abi

_HIP_IPC_HANDLE_BYTES = 64
_HIP_IPC_MEM_LAZY_ENABLE_PEER_ACCESS = 0x1
_HIP_DEVICE_MALLOC_UNCACHED = 0x3


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * _HIP_IPC_HANDLE_BYTES)]


_hip = None

# W5: live groups, {seq: (creating thread ident, group)}; a group leaves at close()
_LIVE: Dict[int, tuple] = {}
_SEQ = itertools.count(1)
_LIVE_LOCK = threading.Lock()
_LAST = [0]     # the last sequence number handed out


def mark() -> int:
    """The registry position now: groups constructed later have a larger ``_mk_seq``."""
    with _LIVE_LOCK:
        return _LAST[0]


def live_groups() -> List["PeerGroup"]:
    """Every constructed, not yet closed group, oldest first."""
    with _LIVE_LOCK:
        return [g for _, (_, g) in sorted(_LIVE.items())]


def groups_since(since: int, thread: Optional[int] = None) -> List["PeerGroup"]:
    """The live groups the thread ``thread`` (default: the calling one) constructed after ``mark()`` returned
    ``since`` (an init runs on the thread that calls it: other threads' groups are never touched)."""
    tid = threading.get_ident() if thread is None else thread
    with _LIVE_LOCK:
        return [g for s, (t, g) in sorted(_LIVE.items()) if s > int(since or 0) and t == tid]


def registry_ids() -> set:
    """ids of the registry's own containers (the ``_LIVE`` dict and its entries): references that do not hold a
    group for anyone."""
    with _LIVE_LOCK:
        return {id(_LIVE)} | {id(v) for v in _LIVE.values()}


class _Closed:
    """What a closed group's pointer attributes become: any use (attribute, index, iteration, int) raises."""

    def __init__(self, what):
        self._what = what

    def _fail(self, *_a, **_k):
        raise RuntimeError(f"mk_runtime.host: {self.__dict__.get('_what')} of a closed PeerGroup")

    def __getattr__(self, name):
        raise AttributeError(f"mk_runtime.host: {self.__dict__.get('_what')}.{name} of a closed PeerGroup")

    __getitem__ = __iter__ = __int__ = __index__ = __call__ = _fail

    def __repr__(self):
        return f"<closed PeerGroup {self.__dict__.get('_what')}>"


def close_since(since: int, thread: Optional[int] = None) -> int:
    """``close()`` every group ``groups_since(since, thread)`` returns, unconditionally (the caller knows nobody
    holds them; ``mk_runtime.guard`` does not use this: it closes only the groups nothing outside the refused init
    still reaches); the number closed."""
    gs = groups_since(since, thread)
    for g in gs:
        g.close()
    return len(gs)


def _lib():
    global _hip
    if _hip is not None:
        return _hip
    for name in ("libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    else:
        raise RuntimeError("libamdhip64 not found")
    lib.hipIpcGetMemHandle.argtypes = [ctypes.POINTER(_IpcHandle), ctypes.c_void_p]
    lib.hipIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), _IpcHandle, ctypes.c_uint]
    lib.hipIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
    lib.hipExtMallocWithFlags.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
    lib.hipFree.argtypes = [ctypes.c_void_p]
    lib.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    lib.hipMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.hipMemGetAddressRange.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
                                          ctypes.c_void_p]
    lib.hipGetErrorString.restype = ctypes.c_char_p
    lib.hipGetErrorString.argtypes = [ctypes.c_int]
    _hip = lib
    return lib


def _check(err: int, what: str) -> None:
    if int(err) != 0:
        msg = _lib().hipGetErrorString(int(err))
        raise RuntimeError(f"{what} failed: {msg.decode() if msg else err}")


def _alloc_uncached(nbytes: int) -> int:
    ptr = ctypes.c_void_p()
    _check(_lib().hipExtMallocWithFlags(ctypes.byref(ptr), nbytes, _HIP_DEVICE_MALLOC_UNCACHED),
           "hipExtMallocWithFlags")
    _check(_lib().hipMemset(ptr, 0, nbytes), "hipMemset")
    return int(ptr.value)


def _handle_of(base_ptr: int) -> bytes:
    h = _IpcHandle()
    _check(_lib().hipIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(base_ptr)), "hipIpcGetMemHandle")
    return bytes(ctypes.string_at(ctypes.byref(h), _HIP_IPC_HANDLE_BYTES))


def _open(handle: bytes) -> int:
    h = _IpcHandle()
    ctypes.memmove(ctypes.byref(h), handle, _HIP_IPC_HANDLE_BYTES)
    ptr = ctypes.c_void_p()
    _check(_lib().hipIpcOpenMemHandle(ctypes.byref(ptr), h, _HIP_IPC_MEM_LAZY_ENABLE_PEER_ACCESS),
           "hipIpcOpenMemHandle")
    return int(ptr.value)


def _storage_base(t: torch.Tensor) -> int:
    """Base of the HIP allocation holding ``t``.

    The torch caching allocator carves small tensors out of larger segments; an IPC
    handle names the whole segment, so peers need the offset from the segment base.
    """
    base, size = ctypes.c_void_p(), ctypes.c_size_t()
    _check(_lib().hipMemGetAddressRange(ctypes.byref(base), ctypes.byref(size), ctypes.c_void_p(t.data_ptr())),
           "hipMemGetAddressRange")
    return int(base.value)


class PeerGroup:
    """Control regions + named peer buffers for one TP group.

    ``buffers`` maps a name to a byte size; each becomes a torch uint8 tensor on this
    rank, IPC-exported to every peer. ``n_mailboxes`` sizes the control region.
    """

    def __init__(self, *, rank: int, world_size: int, device: torch.device,
                 n_mailboxes: int = 256, buffers: Optional[Dict[str, int]] = None,
                 group=None):
        if not 1 <= world_size <= abi.MAX_RANKS:
            raise ValueError(f"world_size {world_size} outside [1, {abi.MAX_RANKS}]")
        self.rank, self.world_size, self.device, self.group = rank, world_size, device, group
        self.region_bytes = abi.region_bytes(n_mailboxes)
        self._opened: List[int] = []
        self._region = 0
        self._mk_seq = 0
        self.closed = False
        try:
            self._region = _alloc_uncached(self.region_bytes)
            self.buffers: Dict[str, torch.Tensor] = {
                name: torch.zeros(int(nbytes), dtype=torch.uint8, device=device)
                for name, nbytes in (buffers or {}).items()
            }
            mine = {"region": (_handle_of(self._region), 0)}
            for name, t in self.buffers.items():
                mine[name] = (_handle_of(_storage_base(t)), t.data_ptr() - _storage_base(t))
            everyone = self._all_gather(mine)
            self.region_ptrs = self._resolve(everyone, "region", self._region)
            self.buffer_ptrs = {name: self._resolve(everyone, name, t.data_ptr())
                                for name, t in self.buffers.items()}
            self.region_ptrs_dev = self._dev_array(self.region_ptrs)
            self.buffer_ptrs_dev = {name: self._dev_array(p) for name, p in self.buffer_ptrs.items()}
        except BaseException:
            # W5: never leak the peers' mappings or the region of a group nobody will hold
            self.close()
            raise
        with _LIVE_LOCK:
            _LAST[0] = self._mk_seq = next(_SEQ)
            _LIVE[self._mk_seq] = (threading.get_ident(), self)

    # -- exchange -----------------------------------------------------------
    def _all_gather(self, obj):
        if self.world_size == 1:
            return [obj]
        out = [None] * self.world_size
        dist.all_gather_object(out, obj, group=self.group)
        return out

    def _resolve(self, everyone, name, own_ptr) -> List[int]:
        ptrs = []
        for r, entry in enumerate(everyone):
            if r == self.rank:
                ptrs.append(int(own_ptr))
                continue
            handle, offset = entry[name]
            base = _open(handle)
            self._opened.append(base)
            ptrs.append(base + int(offset))
        return ptrs

    def _dev_array(self, ptrs: List[int]) -> torch.Tensor:
        return torch.tensor(ptrs, dtype=torch.int64, device=self.device)

    # -- accessors ----------------------------------------------------------
    @property
    def region(self) -> int:
        if self.closed:
            raise RuntimeError("mk_runtime.host: region of a closed PeerGroup")
        return self._region

    def _read_u64(self, offset: int) -> int:
        buf = (ctypes.c_uint64 * 1)()
        torch.cuda.synchronize(self.device)
        _check(_lib().hipMemcpy(ctypes.byref(buf), ctypes.c_void_p(self._region + offset), 8, 2),
               "hipMemcpy D2H")
        return int(buf[0])

    def error(self) -> Optional[abi.ErrorInfo]:
        return abi.decode_error(self._read_u64(abi.OFF_ERROR))

    def launches(self) -> int:
        return self._read_u64(abi.OFF_LAUNCHES)

    def raise_if_error(self) -> None:
        info = self.error()
        if info is not None:
            raise RuntimeError(f"monokernel fail-stop on rank {self.rank}: {info}")

    def reset(self) -> None:
        """Zero the control region (between test cases; never on the decode path)."""
        torch.cuda.synchronize(self.device)
        _check(_lib().hipMemset(ctypes.c_void_p(self._region), 0, self.region_bytes), "hipMemset")
        torch.cuda.synchronize(self.device)

    def close(self) -> None:
        """Close the peers' IPC mappings and free the control region (idempotent; leaves the registry). The group is
        poisoned afterwards (module doc): its pointer attributes raise on use."""
        self.closed = True
        for name in ("region_ptrs", "buffer_ptrs", "region_ptrs_dev", "buffer_ptrs_dev"):
            setattr(self, name, _Closed(name))
        with _LIVE_LOCK:
            _LIVE.pop(getattr(self, "_mk_seq", 0), None)
        for base in self._opened:
            try:
                _lib().hipIpcCloseMemHandle(ctypes.c_void_p(base))
            except Exception:
                pass
        self._opened = []
        if self._region:
            region, self._region = self._region, 0
            _lib().hipFree(ctypes.c_void_p(region))
