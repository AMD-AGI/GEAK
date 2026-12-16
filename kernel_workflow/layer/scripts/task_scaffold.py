#!/usr/bin/env python3
"""Vendor the multi-rank harness into a layer task dir and pin it.

  task_scaffold.py vendor --task T [--no-runtime] [--framework vllm|sglang] [--ut-mode lite [--input-source prefix]]
      copies into T:
        harness_lib.py, leg_runner.py, overlay_setup.py   (<GEAK>/e2e_workflow/scripts, unchanged)
        mp_harness.py, tp_group_lock.py, layer_capture.py,
        cases_vllm.py, layer_compare.py                    (this dir)
        cases_sglang.py, layer_capture_sglang.py           (this dir; framework sglang only)
        topk_out.py, cases_sglang_topk.py                  (this dir; --topk-harness only: an SGLang layer whose
                                                            forward takes prev_topk_indices, U3)
        synth_ref.py, prefix_live.py, prune_checkpoint.py  (this dir; --ut-mode lite (a layer task; a stage dir omits
                                                            it): the live reference; + prefix_live_sglang.py for sglang)
        unittest.py                                        (shim -> mp_harness.main)
        kernel_src/mk_runtime/                             (runtime package, unless --no-runtime)
      creates T/baseline_overlay/ if absent.
  task_scaffold.py pin --task T [--extra REL ...]
      writes meta.integrity = sha256 of the vendored harness files, cases.py,
      reference_io/ and layer_weights/ (if present), ut_manifest.json and facts/ (if present: the
      lite reference is generated from them) and every --extra path. A layer task's meta must be
      ut_mode lite, input_source prefix (a stage dir's meta, with ``stage``, has neither).

``kernel_src/`` is the optimizer's workspace and is never pinned. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_WF = os.path.dirname(_HERE)                       # <GEAK>/kernel_workflow/layer
_GEAK = os.path.dirname(os.path.dirname(_WF))      # the GEAK checkout this workflow lives in
_E2E = os.path.join(_GEAK, "e2e_workflow", "scripts")
_RUNTIME = os.path.join(_WF, "runtime", "mk_runtime")

E2E_FILES = ("harness_lib.py", "leg_runner.py", "overlay_setup.py")
# + the framework shims and their capability mechanism (fw_port B: frameworks.SHIM_FILES, vendored by every framework)
SHIM_FILES = ("ut_contract.py", "fw_vllm.py", "fw_sglang.py")
OWN_FILES = ("mp_harness.py", "tp_group_lock.py", "layer_capture.py", "cases_vllm.py", "layer_compare.py") + SHIM_FILES
# Every framework's own files: pin() hashes the ones a task has, so a vLLM task's pins are unchanged.
ALL_OWN_FILES = OWN_FILES + ("cases_sglang.py", "layer_capture_sglang.py")
# UT-lite (docs/ut_lite_design.md): the generator a lite task vendors, and what its reference is a function of
LITE_FILES = ("synth_ref.py",)
# input_source prefix (U10): the in-process truncated model and the checkpoint cut (frameworks.PREFIX_OWN_FILES)
PREFIX_FILES = ("prefix_live.py", "prune_checkpoint.py")
# SGLang + input_source prefix (U11): the SGLang generator (frameworks.SGLANG_PREFIX_OWN_FILES)
SGLANG_PREFIX_FILES = ("prefix_live_sglang.py",)
LITE_PINNED = ("ut_manifest.json", "facts")
# U3: the harness of an SGLang layer that may return its own top-k (topk_out.FILES; vendored with --topk-harness only)
TOPK_FILES = ("topk_out.py", "cases_sglang_topk.py")
# existence-filtered in pin(): a task without the top-k harness pins exactly what it pinned before
PINNED = E2E_FILES + ALL_OWN_FILES + LITE_FILES + PREFIX_FILES + SGLANG_PREFIX_FILES + TOPK_FILES + ("unittest.py", "cases.py")


def own_files(framework="vllm"):
    """The files of this dir a task of ``framework`` vendors (frameworks.Framework.own_files)."""
    sys.path.insert(0, _HERE)
    try:
        import frameworks
    finally:
        sys.path.pop(0)
    return tuple(frameworks.get(framework).own_files)

UNITTEST_SHIM = '''#!/usr/bin/env python3
"""Layer task unittest: correctness + timing on every rank of the TP group (see mp_harness.py)."""
import importlib.util
import os
import sys

_TASK = os.path.dirname(os.path.abspath(__file__))
# This file shadows the stdlib ``unittest``; keep the task dir off sys.path.
sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != _TASK]
_spec = importlib.util.spec_from_file_location("mp_harness", os.path.join(_TASK, "mp_harness.py"))
_mp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mp)

if __name__ == "__main__":
    sys.exit(_mp.main(_TASK, sys.argv[1:]))
'''


def _ignore(_dir, names):
    return [n for n in names if n == "__pycache__" or n.endswith(".pyc")]


def _require_lite_prefix(meta):
    sys.path.insert(0, _HERE)
    try:
        import frameworks
    finally:
        sys.path.pop(0)
    frameworks.require_lite_prefix(meta)


def e2e_sources():
    """``{name: path}`` of the upstream harness files (``<GEAK>/e2e_workflow/scripts``); a missing one exits loudly."""
    out = {name: os.path.join(_E2E, name) for name in E2E_FILES}
    missing = [p for p in out.values() if not os.path.isfile(p)]
    if missing:
        raise SystemExit(f"task_scaffold: upstream harness file(s) {missing} missing (expected under {_E2E}, "
                         "the GEAK checkout's e2e_workflow/scripts)")
    return out


def vendor(task, runtime=True, framework="vllm", ut_mode=None, input_source="prefix", topk=False):
    """``ut_mode``: ``lite`` for a layer task (vendors the live-reference generator; input_source must be prefix),
    None for a stage dir (the harness only). ``topk``: also the returned-top-k harness (``TOPK_FILES``; an SGLang
    task whose meta names ``layer_harness: cases_sglang_topk``)."""
    if topk and framework != "sglang":
        raise ValueError(f"--topk-harness is an SGLang layer harness (framework {framework!r})")
    if ut_mode is not None:
        _require_lite_prefix({"ut_mode": ut_mode, "input_source": input_source})
    src = e2e_sources()
    task = os.path.abspath(task)
    os.makedirs(task, exist_ok=True)
    for name in E2E_FILES:
        shutil.copy2(src[name], os.path.join(task, name))
    lite = (LITE_FILES + PREFIX_FILES + (SGLANG_PREFIX_FILES if framework == "sglang" else ())) \
        if ut_mode == "lite" else ()
    for name in own_files(framework) + lite + (TOPK_FILES if topk else ()):
        shutil.copy2(os.path.join(_HERE, name), os.path.join(task, name))
    with open(os.path.join(task, "unittest.py"), "w") as fh:
        fh.write(UNITTEST_SHIM)
    os.makedirs(os.path.join(task, "baseline_overlay"), exist_ok=True)
    if runtime:
        dst = os.path.join(task, "kernel_src", "mk_runtime")
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(_RUNTIME, dst, ignore=_ignore)
    return task


def pin(task, extra=()):
    sys.path.insert(0, _HERE)
    try:
        import mp_harness
    finally:
        sys.path.pop(0)
    task = os.path.abspath(task)
    meta_path = os.path.join(task, "meta.json")
    with open(meta_path) as fh:
        meta = json.load(fh)
    if not meta.get("stage"):
        _require_lite_prefix(meta)
    rels = [r for r in PINNED if os.path.exists(os.path.join(task, r))]
    rels += [d for d in ("reference_io", "layer_weights") if os.path.isdir(os.path.join(task, d))]
    rels += [r for r in LITE_PINNED if os.path.exists(os.path.join(task, r))]
    rels += list(extra)
    integrity = {}
    for rel in rels:
        path = os.path.join(task, rel)
        if rel.split(os.sep)[0] == "kernel_src":
            raise ValueError(f"{rel}: kernel_src/ is the optimizer workspace and cannot be pinned")
        # Cached, so the unittest run right after the pin does not hash the weights again.
        integrity[rel] = mp_harness.sha256_path(path, cache=True)
    meta["integrity"] = integrity
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)
    return integrity


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("vendor")
    v.add_argument("--task", required=True)
    v.add_argument("--no-runtime", action="store_true")
    v.add_argument("--framework", default="vllm", help="vllm | sglang: which layer-harness files to vendor")
    v.add_argument("--ut-mode", default=None,
                   help="lite (a layer task): also vendor the live-reference generator (synth_ref.py, prefix_live.py, "
                        "prune_checkpoint.py)")
    v.add_argument("--input-source", default="prefix",
                   help="prefix (the only one): no server, no dump")
    v.add_argument("--topk-harness", action="store_true",
                   help="also vendor topk_out.py + cases_sglang_topk.py (an SGLang layer that may return its own top-k)")
    p = sub.add_parser("pin")
    p.add_argument("--task", required=True)
    p.add_argument("--extra", action="append", default=[])
    a = ap.parse_args(argv)
    try:
        if a.cmd == "vendor":
            print(vendor(a.task, runtime=not a.no_runtime, framework=a.framework, ut_mode=a.ut_mode,
                         input_source=a.input_source, topk=a.topk_harness))
        else:
            print(json.dumps(pin(a.task, a.extra), indent=2))
    except ValueError as e:
        raise SystemExit(f"task_scaffold {a.cmd}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
