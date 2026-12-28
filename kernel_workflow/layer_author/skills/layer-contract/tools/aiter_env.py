"""Preflight of the AITER environment a Freeze will run in: filesystem only, warn-only, never raises.

OLD ``freeze_plan main`` / ``fw_probe static`` called it with the effective env of the Freeze; here an operator runs
``python3 -B aiter_env.py`` in the deployment container (``os.environ``) and ``aiter_tables.py`` imports ``pkg_dir`` /
``effective_tmpdir``. It never imports ``aiter`` (``aiter/__init__.py`` imports
torch; ``aiter/jit/core.py`` at import detects the GPU arch, ``os.makedirs($AITER_JIT_DIR)`` and ``<jit dir>/build``),
only ``importlib.util.find_spec`` (does not execute a top-level package; same as doctor_rules._aiter_pkg_dir) plus
``glob`` / ``os.stat``. Not vendored into tasks: no task bytes or pins depend on it.

``preflight(environ, pkg=None)`` -> a list of hazards ``{"id", "message", "details"}`` (``message`` one line, ending
with the exact fix; ``details`` a json-safe dict); ``[]`` when clean or on any internal error. Hazards:

  aiter_jit_dir_hides_prebuilt (MM-I1)  ``AITER_JIT_DIR`` is set and the installed AITER is a wheel (``<pkg>/install_mode``
      = ``install``) shipping prebuilt ``<pkg>/jit/*.so`` of which some are not in ``$AITER_JIT_DIR``. AITER then imports
      every module as a top-level name from ``$AITER_JIT_DIR`` only (amd-aiter 0.1.26 ``jit/core.py:769-782``
      get_user_jit_dir: ``"AITER_JIT_DIR" in os.environ`` -> ``sys.path.insert(0, path)``; ``:977-984``
      get_module_custom_op: ``importlib.import_module(md_name)``, not ``aiter.jit.<md>``), so a shipped module is
      ``ModuleNotFoundError`` -> ``compile_ops`` rebuilds it under ``$AITER_JIT_DIR/build`` and the wheel (no csrc)
      fails: ``[aiter] build [module_gemm_a8w8_blockscale] under .../aiter_jit/build/... failed`` (dev_robust
      a2_mimo_v032 run.out:35; freeze_doctor FD-AITER-JIT-EMPTY rescues it at run time). Silent for a develop / source
      checkout (rebuilds from its csrc work: w3-rb-sgl1126 rebuilt 19), for a package without prebuilt .so (w3-dsv4p,
      w3-glm53), and for ``AITER_JIT_DIR`` = ``<pkg>/jit`` itself.
  aiter_config_tmpdir (DS-I1)  an ``AITER_CONFIG_*`` pins a table set of two or more files (``os.pathsep``-separated)
      and the process temp dir is the container-shared default. AITER merges those files and writes the result to
      ``tempfile.gettempdir()/aiter_configs/<family>.csv`` (``jit/core.py:559-657`` update_config_files: a single path is
      returned as is, more are merged and written there, ``mp_lock`` + ``os.replace``), one path per family for every
      process of the container -- an unpinned process writes its default merge to the same file, so a pinned table
      races. ``tempfile`` silently falls back to ``/tmp`` when ``TMPDIR`` / ``TEMP`` / ``TMP`` are unset, empty, missing
      or not writable (``tempfile.py`` _candidate_tempdir_list / _get_default_tempdir), so the check resolves the
      directory the same way and fires when it is ``/tmp``, ``/var/tmp`` or ``/usr/tmp``.

Neither hazard fires on the clean w3-* / mk-* images (no ``AITER_CONFIG_*``; vllm032 / vllmnt jit dirs seeded, sgl1126
develop, dsv4p / glm53 ship no .so).

The validated deterministic-reference combos (OLD ``REPRO_COMBOS`` / ``U3_WHEN``, USER_DECISIONS F7) are Freeze
knowledge, not a tool: kernel-ut ``layer/examples/tools/aiter_repro_combos.json`` (version-labelled rows; MKSLIM3-T4).
"""

from __future__ import annotations

import glob
import importlib.util
import os

JIT_HAZARD = "aiter_jit_dir_hides_prebuilt"
TMP_HAZARD = "aiter_config_tmpdir"
# tempfile._candidate_tempdir_list (posix): the env candidates in order, then these shared defaults
TMP_ENV = ("TMPDIR", "TEMP", "TMP")
SHARED_TMP = ("/tmp", "/var/tmp", "/usr/tmp")
CONFIG_PREFIX = "AITER_CONFIG_"
_SHOW = 3          # missing module names in the message
_KEEP = 16         # ... and in details


def pkg_dir(find_spec=importlib.util.find_spec):
    """The installed aiter package dir (``submodule_search_locations[0]``), or "" -- never imports it."""
    try:
        spec = find_spec("aiter")
    except (ImportError, ValueError):
        return ""
    locs = list(getattr(spec, "submodule_search_locations", None) or []) if spec else []
    return locs[0] if locs else ""


def install_mode(pkg):
    """``develop`` | ``install`` like ``aiter/jit/core.py:713-727``: ``<pkg>/install_mode`` (``jit/../install_mode``);
    a missing file is develop (``pip install -e``)."""
    try:
        with open(os.path.join(pkg, "install_mode")) as fh:
            return "develop" if fh.read().strip() == "develop" else "install"
    except FileNotFoundError:
        return "develop"


def jit_dir_hazard(environ, pkg=None):
    if "AITER_JIT_DIR" not in environ:                  # core.py tests membership, not truthiness
        return None
    pkg = pkg_dir() if pkg is None else pkg
    if not pkg:
        return None
    src = os.path.join(pkg, "jit")
    shipped = sorted(os.path.basename(p) for p in glob.glob(os.path.join(src, "*.so")))
    if not shipped:                                     # a source checkout without prebuilt modules
        return None
    jd = environ.get("AITER_JIT_DIR") or ""
    if jd and os.path.isdir(jd) and os.path.realpath(jd) == os.path.realpath(src):
        return None
    if install_mode(pkg) == "develop":                  # rebuilds from the checkout's csrc
        return None
    # names, not module_* only (vllmnt ships mha_varlen_fwd_*.so); a dangling link does not count (import fails)
    missing = [n for n in shipped if not (jd and os.path.isfile(os.path.join(jd, n)))]
    if not missing:
        return None
    if jd:
        fix = f"unset AITER_JIT_DIR (AITER then imports {src}) or seed it: mkdir -p {jd} && cp -n {src}/*.so {jd}/"
    else:
        fix = f"unset AITER_JIT_DIR (an empty value is not 'unset' for AITER; it then imports {src})"
    msg = (f"AITER_JIT_DIR={jd or '(empty)'} lacks {len(missing)} of the {len(shipped)} modules the installed aiter "
           f"wheel ships prebuilt in {src} (e.g. {', '.join(missing[:_SHOW])}); AITER then imports modules only from "
           f"AITER_JIT_DIR and JIT-rebuilds the missing ones, which fails for a wheel install (MM-I1); fix: {fix}")
    return {"id": JIT_HAZARD, "message": msg,
            "details": {"aiter_jit_dir": jd, "package_jit": src, "install_mode": "install",
                        "shipped": len(shipped), "missing_n": len(missing), "missing": missing[:_KEEP], "fix": fix}}


def _writable_dir(d):
    return os.path.isdir(d) and os.access(d, os.W_OK | os.X_OK)


def effective_tmpdir(environ):
    """(dir, env name or None) ``tempfile.gettempdir()`` would pick under ``environ`` (os.access instead of its
    test-file write: no write here). An empty value is skipped like tempfile does."""
    for name in TMP_ENV:
        v = environ.get(name)
        if v and _writable_dir(os.path.abspath(v)):
            return os.path.abspath(v), name
    for d in SHARED_TMP:
        if _writable_dir(d):
            return d, None
    return os.getcwd(), None


def pinned_merges(environ):
    """``AITER_CONFIG_*`` whose (stripped, like get_config_file) value names more than one path: those are merged and
    written under gettempdir(); a single path is used in place."""
    return sorted(k for k, v in environ.items()
                  if k.startswith(CONFIG_PREFIX) and os.pathsep in str(v or "").strip())


def tmpdir_hazard(environ):
    pins = pinned_merges(environ)
    if not pins:
        return None
    d, via = effective_tmpdir(environ)
    if via and os.path.realpath(d) not in SHARED_TMP:
        return None
    given = {n: environ[n] for n in TMP_ENV if n in environ}
    why = (f"TMPDIR={given['TMPDIR']!r} is not an existing writable directory" if "TMPDIR" in given and via is None
           else f"{via}={d} is the shared default" if via else "TMPDIR is unset")
    fix = "set TMPDIR=<a private existing writable dir> in the deployment env (freeze_plan --env TMPDIR=...)"
    msg = (f"{', '.join(pins)} pins a merged AITER tuned table, which AITER writes to "
           f"{os.path.join(d, 'aiter_configs')}/<family>.csv shared by every process of the container ({why}; "
           f"tempfile falls back to the shared dir), so another process's merge can replace it (DS-I1); fix: {fix}")
    return {"id": TMP_HAZARD, "message": msg,
            "details": {"pinned": pins, "tmpdir": d, "tmp_env": given, "fix": fix}}


def preflight(environ, pkg=None):
    """Every hazard of ``environ`` (a mapping: the effective env of the Freeze); ``[]`` when clean. Never raises."""
    out = []
    for check in (lambda: jit_dir_hazard(environ, pkg), lambda: tmpdir_hazard(environ)):
        try:
            h = check()
        except Exception:  # noqa: BLE001  (a preflight never fails the step that calls it)
            h = None
        if h:
            out.append(h)
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(preflight(dict(os.environ)), indent=1))
