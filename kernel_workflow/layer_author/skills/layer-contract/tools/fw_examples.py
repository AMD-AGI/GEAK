#!/usr/bin/env python3
"""Load a framework example of the Contract tools (framework-neutral; MKSLIM WP-D2b).

The contract tools never name a framework internal. What a framework's internals look like to the draft -- which
serve args select which backend table, how its KV pool / residual stream / speculative args are recorded, which of
its modules an image probe imports -- lives in examples labelled with the exact framework version they were written
and verified for:

    layer-contract/examples/<framework>/<role>_<framework>*.py      (WRITTEN_FOR = {"<framework>": "<version>", ...})

``load(framework, role)`` returns that module (loaded by path, once per process). An agent whose installed framework
differs adapts a copy (``references/framework_internals.md``: where to look, what to capture, how to verify) and
points the tools at its directory with ``MK_CONTRACT_FW_DIR=<dir>`` (``<dir>/<role>_<framework>*.py`` wins over the
shipped example). A missing / broken example raises :class:`FwExampleError`, which the caller turns into a draft
problem naming the example: the neutral code goes on (the version-drift contract, tests/test_contract_fw_examples.py).
"""
from __future__ import annotations

import glob
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(os.path.dirname(HERE), "examples")
OVERRIDE_ENV = "MK_CONTRACT_FW_DIR"
_CACHE = {}


class FwExampleError(RuntimeError):
    """A framework example is missing or failed (import or call): the message names the file and its label."""


def path(framework, role):
    """The example file of ``role`` for ``framework``: ``$MK_CONTRACT_FW_DIR/<role>_<framework>*.py`` first, else
    the shipped ``examples/<framework>/<role>_<framework>*.py``; None when neither exists (more than one match in a
    directory is an error: the label must be unambiguous)."""
    fw = str(framework or "").strip().lower()
    dirs = [d for d in (os.environ.get(OVERRIDE_ENV) or "",) if d] + [os.path.join(EXAMPLES, fw)]
    for d in dirs:
        got = sorted(glob.glob(os.path.join(d, f"{role}_{fw}*.py")))
        if len(got) > 1:
            raise FwExampleError(f"{len(got)} examples for {role}/{fw} in {d}: {[os.path.basename(g) for g in got]}")
        if got:
            return got[0]
    return None


def label(mod):
    """``"<file> (written for <framework> <version>, ...)"`` of a loaded example."""
    w = getattr(mod, "WRITTEN_FOR", None) or {}
    return f"{getattr(mod, '__file__', '?')} (written for {', '.join(f'{k} {v}' for k, v in w.items()) or '?'})"


def load(framework, role):
    """The example module of ``role`` for ``framework`` (cached per file). Raises :class:`FwExampleError` when there
    is none or its import fails (e.g. a renamed framework module it reads at import time)."""
    p = path(framework, role)
    if p is None:
        raise FwExampleError(f"no {role} example for framework {framework!r} under {EXAMPLES}"
                             f" (or ${OVERRIDE_ENV})")
    if p in _CACHE:
        return _CACHE[p]
    name = "_fwex_" + os.path.splitext(os.path.basename(p))[0]
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    added = HERE not in sys.path
    if added:
        sys.path.insert(0, HERE)        # an example imports the neutral tools (backend_table, ...) by name
    _dwb, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(mod)
    except Exception as e:  # noqa: BLE001  (any failure of the example is the example's, named with its label)
        raise FwExampleError(f"{p}: import failed: {type(e).__name__}: {e}") from e
    finally:
        sys.dont_write_bytecode = _dwb
        if added and HERE in sys.path:
            sys.path.remove(HERE)
    _CACHE[p] = mod
    return mod


def get(framework, role, attr, default=None):
    """``load(framework, role).<attr>``, or ``default`` when the example is missing / broken or has no ``attr``."""
    try:
        return getattr(load(framework, role), attr, default)
    except FwExampleError:
        return default


def reading(framework, role, attr, default=None):
    """``attr`` of ``framework``'s ``role`` example, else (the example does not define it, or there is none) the
    default framework's (``frameworks.DEFAULT``): the readings the draft applied to every task before they moved
    into examples (MKSLIM3 WP-T2), so a framework example overrides only what differs. ``default`` when neither
    defines it (a missing / broken example is reported by its caller, e.g. ``contract_draft._framework_facts``)."""
    import frameworks as FW
    for fw in dict.fromkeys((str(framework or FW.DEFAULT).strip().lower(), FW.DEFAULT)):
        v = get(fw, role, attr, None)
        if v is not None:
            return v
    return default
