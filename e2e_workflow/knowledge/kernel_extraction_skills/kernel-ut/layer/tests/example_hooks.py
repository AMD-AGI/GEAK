"""The example ``hooks/`` package per framework as a task gets it (``layer/tools/vendor_hooks.py``).

``copy(fw, dest)`` / ``hooks_dir(fw)``: the in-tree package (one source per file under ``layer/examples/``).
``copy(fw, dest, proven=True)`` / ``proven_dir(fw)``: the whole proven package (``vendor_hooks.PROVEN_REV``, git
objects), incl. the variant harnesses retired from the tree (vLLM tv1, SGLang DeepSeek-V4); ``shim(rel)``: a family
shim's path (tree, else materialised from the proven rev). Without the git history these skip (pytest.skip)."""
import atexit
import importlib.util
import os
import shutil
import tempfile

import pytest

LAYER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_VH = {}
_DIRS = {}


def vh():
    if "m" not in _VH:
        spec = importlib.util.spec_from_file_location("_t_vendor_hooks", os.path.join(LAYER, "tools", "vendor_hooks.py"))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _VH["m"] = m
    return _VH["m"]


def _root():
    if "root" not in _DIRS:
        _DIRS["root"] = tempfile.mkdtemp(prefix="mk_t_hooks_")
        atexit.register(shutil.rmtree, _DIRS["root"], True)
    return _DIRS["root"]


def proven_available():
    try:
        vh()._git("cat-file", "-e", f"{vh().PROVEN_REV}^{{commit}}")
        return True
    except vh().VendorError:
        return False


def _need_proven():
    if not proven_available():
        pytest.skip(f"proven package rev {vh().PROVEN_REV[:8]} not in this checkout's git history", allow_module_level=True)


def copy(fw, dest, proven=False):
    """Materialise the package of ``fw`` into ``dest`` (dest must not hold other bytes)."""
    if proven:
        _need_proven()
    vh().vendor(fw, str(dest), rev=vh().PROVEN_REV if proven else None)
    return str(dest)


def hooks_dir(fw):
    if fw not in _DIRS:
        _DIRS[fw] = copy(fw, os.path.join(_root(), fw, "hooks"))
    return _DIRS[fw]


def proven_dir(fw):
    k = "proven:" + fw
    if k not in _DIRS:
        _DIRS[k] = copy(fw, os.path.join(_root(), "proven_" + fw, "hooks"), proven=True)
    return _DIRS[k]


def shim(rel):
    """Path of ``examples/<rel>`` (``<family>/<fw>_<x>/layer_hooks.py`` or the dir): the tree copy, else the proven
    rev's (a retired shim)."""
    rel = rel if rel.endswith(".py") else rel.rstrip("/") + "/layer_hooks.py"
    p = os.path.join(LAYER, "examples", rel)
    if os.path.isfile(p):
        return p
    _need_proven()
    out = os.path.join(_root(), "shims", rel)
    if not os.path.isfile(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "wb") as fh:
            fh.write(vh().shim_bytes(os.path.dirname(rel), vh().PROVEN_REV))
    return out
