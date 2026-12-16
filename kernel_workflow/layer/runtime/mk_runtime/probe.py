"""The probe build's side of ``stage_probe.py`` (docs/direct_layer.md §5.1; Python, torch only when used).

A layer kernel written for route=direct keeps one ``stage_<id>`` device function per stage. Its
**probe build** (``MK_PROBE=1`` in the environment; a separate build with its own kernel name, like the
``_prof`` timeline variant, never the installed launcher's) makes every stage port readable after the
call. The adapter, after each eligible call in probe mode:

    from mk_runtime import probe
    if probe.enabled():
        torch.cuda.current_stream().synchronize()
        for (stage, port), t in port_values.items():     # every input and output port of stages.json
            probe.put(stage, port, t)                    # a tensor, or raw bytes + dtype= / shape=
        probe.note(blocks=n_blocks, kernel=name)         # the grid it really ran
        probe.error(group.error_word(), SITE_TABLE)      # the sticky error word, mk_runtime/sites.py table

- ``put``: the value the kernel left at the port (hand-off buffers, layer inputs and outputs); copied
  at once, so the next call cannot overwrite it. A port a stage reads and its producer writes is put
  under both names (``("attn", "q_rot")`` and ``("qk_rope", "q_rot")``) when both are in stages.json.
- ``requested_blocks()``: ``MK_PROBE_BLOCKS`` (the probe's ``--blocks`` leg); the probe build runs with
  that many workgroups (None: its own count) and reports the count it used with ``note(blocks=...)``.
- State the kernel writes (the KV cache) is read by the probe itself from the cache the harness passed;
  the adapter does nothing for it.

``stage_probe.py`` (the driver, same process) calls ``begin()`` before and ``take()`` after each call. The
state lives in one shared namespace, so a second import of this module (another sys.path entry for
``mk_runtime``) sees the same records.
"""

from __future__ import annotations

import os
import sys
import types

ENV = "MK_PROBE"
BLOCKS_ENV = "MK_PROBE_BLOCKS"
_STATE = "_mk_runtime_probe_state"

DTYPES = {"bf16": "bfloat16", "bfloat16": "bfloat16", "fp16": "float16", "f16": "float16", "float16": "float16",
          "fp32": "float32", "f32": "float32", "float32": "float32", "int64": "int64", "i64": "int64",
          "int32": "int32", "i32": "int32", "int16": "int16", "int8": "int8", "uint8": "uint8",
          "fp8_e4m3fnuz": "float8_e4m3fnuz", "fp8_e4m3fn": "float8_e4m3fn", "fp8_e4m3": "float8_e4m3fn"}


def _state():
    st = sys.modules.get(_STATE)
    if st is None:
        st = types.ModuleType(_STATE)
        st.ports, st.info, st.error, st.sites, st.calls = {}, {}, 0, {}, 0
        sys.modules[_STATE] = st
    return st


def enabled() -> bool:
    """True in the probe build (``MK_PROBE=1``)."""
    return os.environ.get(ENV, "") == "1"


def requested_blocks():
    """The workgroup count the probe asks for (``MK_PROBE_BLOCKS``), or None for the build's own."""
    v = os.environ.get(BLOCKS_ENV, "").strip().lower()
    if not v or v in ("all", "0", "default"):
        return None
    return int(v)


def torch_dtype(name):
    import torch
    key = str(name).strip().lower().replace("torch.", "")
    return getattr(torch, DTYPES.get(key, key))


def put(stage: str, port: str, value, *, dtype=None, shape=None):
    """Record the value of ``stage``'s ``port`` after this call (copied to the host now). ``value``: a
    tensor, viewed as ``dtype`` and reshaped to ``shape`` when given (raw uint8 buffers)."""
    import torch
    t = value
    if not torch.is_tensor(t):
        raise TypeError(f"probe.put({stage!r}, {port!r}): not a tensor ({type(value).__name__})")
    t = t.detach()
    if dtype is not None:
        t = t.contiguous().view(torch_dtype(dtype))
    if shape is not None:
        t = t.reshape(tuple(int(x) for x in shape))
    _state().ports.setdefault(str(stage), {})[str(port)] = t.to("cpu", copy=True)


def note(**info):
    """Facts about the call: ``blocks`` (workgroups it ran), ``kernel`` (the probe build's name), ..."""
    _state().info.update(info)


def error(word, sites=None):
    """The control region's error word after the call (an int, or ``abi.ErrorInfo`` / None), and the site
    table that translates it (``mk_runtime.sites``)."""
    from . import abi
    st = _state()
    if isinstance(word, abi.ErrorInfo):
        word = abi.error_word({v: k for k, v in abi.ERR_NAMES.items()}.get(word.cause, 0xFF), word.rank, word.site)
    st.error = int(word or 0)
    if sites:
        st.sites = {int(k): dict(v) for k, v in sites.items()}


def begin():
    """Driver: forget the previous call's records."""
    st = _state()
    st.ports, st.info, st.error = {}, {}, 0
    st.calls += 1


def take():
    """Driver: ``{"ports": {stage: {port: tensor}}, "info": {...}, "error": int, "sites": {...}}`` of the call."""
    st = _state()
    out = {"ports": st.ports, "info": dict(st.info), "error": int(st.error), "sites": dict(st.sites)}
    st.ports, st.info, st.error = {}, {}, 0
    return out
