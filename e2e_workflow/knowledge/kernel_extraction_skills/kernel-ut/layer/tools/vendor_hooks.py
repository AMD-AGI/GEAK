#!/usr/bin/env python3
# new: MKSLIM WP-A (one source per example hook file); MKSLIM2 WP-D1 (proven package by git rev, retired variants).
# UNPINNED method tool (stdlib + the git CLI for --proven / --rev).
"""Materialise the example method package ``<task>/hooks/`` (and a family shim) for one framework.

Two sources, both byte-exact:

* the TREE (default): the in-tree examples under ``layer/examples/`` -- ``shared/hooks/`` (``SHARED``),
  ``probe_sequences/probe_seq.py`` (``PROBE``) and ``<fw>/hooks/``. It is the proven package minus the variant
  harnesses retired from the tree (``RETIRED``: vLLM target_verify tv1, SGLang DeepSeek-V4); every file it writes is
  byte-identical to the proven one (``tests/test_vendor_hooks.py``).
* ``--proven`` (= ``--rev PROVEN_REV``): the whole package exactly as the GPU campaigns ran it (MKUT8 / MKGEN /
  MKE2E: vLLM 0.32 / 0.34, SGLang 0.5.23 / ca4b / 5d9c), read from git objects; byte-identical to what
  ``cp -r layer/examples/<fw>/hooks`` gave at ac592ea6 (``tests/fixtures/vendored_hooks_ac592ea6.json``). Needed for
  a vLLM target_verify (``meta.vllm_tv``) or SGLang DeepSeek-V4 (``meta.sgl_dsv4``) task; needs this checkout's git
  history (run it on the host; a frozen task's ``hooks/`` is a second byte source). Its KV handle classes predate
  ``mk_fields`` (the op template launchers' role declaration, interface README §6), so ``--proven`` also writes
  ``<dest>/mk_fields.json`` = ``layer/examples/proven_mk_fields.json`` for the framework (their declaration by class
  name; prepare_direct hands it to the launchers). Another ``--rev`` gets none: declare the roles yourself.

  python3 -B layer/tools/vendor_hooks.py --fw vllm|sglang --task T [--proven | --rev R]        # -> T/hooks/
  python3 -B layer/tools/vendor_hooks.py --fw vllm|sglang --dest DIR [--check] [--force] [--proven | --rev R]
  python3 -B layer/tools/vendor_hooks.py --shim <family>/<fw>_<x> --task T [--proven]       # -> T/layer_hooks.py
  python3 -B layer/tools/vendor_hooks.py --list [--proven | --rev R]       # every package / shim it can write

Refuses to overwrite a file whose bytes differ (an edited task file) unless ``--force``; files already identical are
left alone; other files in the dest (``prune_checkpoint.py`` from ``prune_select.py --vendor``) are kept.
``--check`` writes nothing and exits 1 when a package file is missing from the dest or differs from its source
(extra files are listed, not a failure). Prints one line ``VENDOR_HOOKS: {...}``.

A DRAFTER task (``--task T`` whose ``meta.json`` ``mt.schema`` is the drafter schema of ``layer/judge/mt_cases.py``
``SCHEMA_DRAFT``, or ``--draft``; MKDRAFT3 G3) also gets ``DRAFT_EXTRAS[fw]`` in its ``hooks/``: the drafter probe
sequences (``probe_seq_draft.py``), the framework's control bodies (``control_bodies_<fw>.py``: the custom drafter
controls its hook ``control_body`` returns), the drafter capture harness (``DRAFT_ONLY``: in
``layer/examples/<fw>/hooks/`` but not in the plain package) and the drafter case model (``mt_cases_draft.py`` = the bytes of
``layer/judge/mt_cases.py``: the proven ``hooks/mt_cases.py`` has no drafter code and ``mk_ut/`` holds only the run-time
half). Tree only (``--proven`` / ``--rev`` with a drafter task is refused); every other task's package is unchanged.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = os.path.dirname(HERE)
EXAMPLES = os.path.join(LAYER, "examples")
SHARED_DIR = os.path.join(EXAMPLES, "shared", "hooks")
SHARED = ("cases_vllm.py", "facts_writer.py", "fw_vllm.py", "layer_capture.py", "mt_cases.py", "prefix_live.py",
          "ut_contract.py")
PROBE = os.path.join(EXAMPLES, "probe_sequences", "probe_seq.py")
PROVEN_FIELDS = os.path.join(EXAMPLES, "proven_mk_fields.json")
FIELDS_FILE = "mk_fields.json"
FRAMEWORKS = ("vllm", "sglang")
HINT = "python3 -B layer/tools/vendor_hooks.py --fw <vllm|sglang> --task <task> [--proven]"
# The commit whose layer/examples hold the whole proven package (== the ac592ea6 blobs of the fixture).
PROVEN_REV = "6b20dde5b2acefc751f38d4e3038f85b9a9e9aca"
# Variant harness files retired from the tree (MKSLIM2 WP-D1); --proven writes them. What each did, its framework
# touch points and how to port it: references/layer-framework.md.
RETIRED = {
    "vllm": ("cases_vllm_tv.py", "fw_vllm_tv.py", "prefix_live_vllm_tv.py", "vllm_tv_guard.py"),
    "sglang": ("cases_sglang_dsv4_mt.py", "layer_capture_sglang_dsv4.py", "prefix_live_sglang_dsv4.py",
               "sgl_dsv4.py"),
}
RETIRED_SHIMS = ("decoder_attn_indexer_2pool/vllm_tv", "dsv4_hc_unfused_sglang/sglang_mt", "dsv4_hc_vllm/vllm_mt")
# MKDRAFT3 G3: the files a DRAFTER task's hooks/ gets besides the package (tree only; module doc)
JUDGE_MT = os.path.join(LAYER, "judge", "mt_cases.py")
DRAFT_EXTRAS = {
    "sglang": {"probe_seq_draft.py": os.path.join(EXAMPLES, "probe_sequences", "probe_seq_draft.py"),
               "control_bodies_sglang.py": os.path.join(EXAMPLES, "sglang", "control_bodies_sglang.py"),
               "mt_cases_draft.py": JUDGE_MT,
               "draft_capture_sglang.py": os.path.join(EXAMPLES, "sglang", "hooks", "draft_capture_sglang.py"),
               "draft_harness_sglang.py": os.path.join(EXAMPLES, "sglang", "hooks", "draft_harness_sglang.py"),
               "draft_replay_sglang.py": os.path.join(EXAMPLES, "sglang", "hooks", "draft_replay_sglang.py")},
}
# files of layer/examples/<fw>/hooks/ that only a drafter task gets (not in the plain package: a target task's
# hooks/ stays byte-identical to what it was before them)
DRAFT_ONLY = {"sglang": ("draft_capture_sglang.py", "draft_harness_sglang.py", "draft_replay_sglang.py")}


class VendorError(ValueError):
    pass


def _git(*args):
    try:
        r = subprocess.run(["git", "-C", LAYER] + list(args), capture_output=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        raise VendorError(f"git unavailable ({exc}); run on the host checkout, or copy the hooks/ of a frozen task "
                          "of the same generation") from None
    if r.returncode != 0:
        raise VendorError(f"git {' '.join(args)} failed: {r.stderr.decode(errors='replace').strip()[-300:]} "
                          "(the proven package needs this checkout's git history)")
    return r.stdout


def _rev_listing(rev, rel_dir):
    out = _git("ls-tree", "--name-only", rev, "--", rel_dir.rstrip("/") + "/")
    return [os.path.basename(x) for x in out.decode().split() if x.endswith(".py")]


def _rev_has(rev, rel):
    try:
        _git("cat-file", "-e", f"{rev}:./{rel}")
        return True
    except VendorError:
        return False


def draft_schema():
    """``SCHEMA_DRAFT`` of ``layer/judge/mt_cases.py`` (read from its source: this tool imports nothing of the judge)."""
    import re
    with open(JUDGE_MT) as fh:
        m = re.search(r'^SCHEMA_DRAFT = "([^"]+)"', fh.read(), re.M)
    if not m:
        raise VendorError(f"{JUDGE_MT} declares no SCHEMA_DRAFT: no drafter case model to vendor")
    return m.group(1)


def is_draft_task(task):
    """True when ``<task>/meta.json`` declares the drafter case model (``meta.mt.schema`` == ``draft_schema()``)."""
    try:
        with open(os.path.join(task, "meta.json")) as fh:
            mt = (json.load(fh) or {}).get("mt")
    except (OSError, ValueError):
        return False
    return isinstance(mt, dict) and mt.get("schema") == draft_schema()


def sources(fw, rev=None, draft=False):
    """{file name: source} of the ``<task>/hooks/`` package of ``fw``: an absolute tree path, or (rev, path relative
    to layer/) for ``rev``. ``draft``: + ``DRAFT_EXTRAS[fw]`` (tree only)."""
    if fw not in FRAMEWORKS:
        raise ValueError(f"unknown framework {fw!r} (one of {', '.join(FRAMEWORKS)})")
    if draft:
        if rev is not None:
            raise VendorError("a drafter task's extras are tree files: no --proven / --rev for a drafter task")
        if fw not in DRAFT_EXTRAS:
            raise VendorError(f"no drafter extras for framework {fw} (DRAFT_EXTRAS: {sorted(DRAFT_EXTRAS)})")
        out = sources(fw)
        clash = sorted(set(out) & set(DRAFT_EXTRAS[fw]))
        if clash:
            raise VendorError(f"drafter extras {clash} clash with package files")
        out.update(DRAFT_EXTRAS[fw])
        return dict(sorted(out.items()))
    if rev is None:
        fw_dir = os.path.join(EXAMPLES, fw, "hooks")
        out = {f: os.path.join(fw_dir, f) for f in sorted(os.listdir(fw_dir)) if f.endswith(".py")
               and f not in DRAFT_ONLY.get(fw, ())}
        for f in SHARED:
            out[f] = os.path.join(SHARED_DIR, f)
        out["probe_seq.py"] = PROBE
        return dict(sorted(out.items()))
    out = {}
    for d in (f"examples/{fw}/hooks", "examples/shared/hooks"):
        if d.endswith("shared/hooks") and not _rev_has(rev, d):
            continue                                    # before the one-source split everything was in <fw>/hooks
        for f in _rev_listing(rev, d):
            out[f] = (rev, f"{d}/{f}")
    if _rev_has(rev, "examples/probe_sequences/probe_seq.py"):
        out["probe_seq.py"] = (rev, "examples/probe_sequences/probe_seq.py")
    return dict(sorted(out.items()))


def _bytes(src):
    if isinstance(src, tuple):
        return _git("show", f"{src[0]}:./{src[1]}")
    with open(src, "rb") as fh:
        return fh.read()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _file_sha(path):
    with open(path, "rb") as fh:
        return _sha(fh.read())


def package(fw, rev=None, draft=False):
    """{file name: bytes} of the package (``draft``: + the drafter extras)."""
    return {f: _bytes(s) for f, s in sources(fw, rev, draft).items()}


def _check(pkg, dest):
    have = sorted(os.listdir(dest)) if os.path.isdir(dest) else []
    missing = [f for f in pkg if not os.path.isfile(os.path.join(dest, f))]
    differs = [f for f in pkg if f not in missing and _file_sha(os.path.join(dest, f)) != _sha(pkg[f])]
    extra = [f for f in have if f not in pkg and f != "__pycache__"]
    return {"missing": missing, "differs": differs, "extra": extra}


def check(fw, dest, rev=None, draft=False):
    """{"missing": [...], "differs": [...], "extra": [...]} of ``dest`` against the package of ``fw``."""
    return _check(package(fw, rev, draft), dest)


def vendor(fw, dest, force=False, rev=None, draft=False):
    """Copy the package into ``dest``; returns {"written": [...], "same": [...]}; ValueError on edited files."""
    pkg = package(fw, rev, draft)
    st = _check(pkg, dest)
    if st["differs"] and not force:
        raise VendorError(f"{dest} holds edited copies of {', '.join(st['differs'])} (not overwritten; --force "
                          "replaces them with the example bytes)")
    os.makedirs(dest, exist_ok=True)
    written = []
    for f, data in pkg.items():
        if f in st["missing"] or f in st["differs"]:
            with open(os.path.join(dest, f), "wb") as fh:
                fh.write(data)
            written.append(f)
    return {"written": written, "same": [f for f in pkg if f not in written]}


def write_fields(fw, dest, rev=None, force=False):
    """``<dest>/mk_fields.json`` for the proven package (module doc); None for the tree (its classes declare
    ``mk_fields``) or another rev. An existing file with other bytes is refused unless ``force``."""
    if rev != PROVEN_REV:
        return None
    with open(PROVEN_FIELDS) as fh:
        doc = json.load(fh)
    data = (json.dumps({"schema": doc["schema"], "written_for": doc["written_for"],
                        "classes": doc["frameworks"][fw]["classes"]}, indent=1, sort_keys=True) + "\n").encode()
    p = os.path.join(dest, FIELDS_FILE)
    if os.path.isfile(p) and _file_sha(p) != _sha(data) and not force:
        raise VendorError(f"{p} exists with other bytes (not overwritten; --force replaces it)")
    with open(p, "wb") as fh:
        fh.write(data)
    return p


def shim_bytes(shim, rev=None):
    """The family shim ``examples/<shim>/layer_hooks.py`` (tree, or at ``rev``)."""
    rel = f"examples/{shim.strip('/')}/layer_hooks.py"
    if rev is None:
        p = os.path.join(LAYER, rel)
        if not os.path.isfile(p):
            hint = " (retired from the tree: add --proven)" if shim.strip("/") in RETIRED_SHIMS else ""
            raise VendorError(f"no shim {rel}{hint}")
        return _bytes(p)
    return _git("show", f"{rev}:./{rel}")


def shims(rev=None):
    """The family shims ``<family>/<fw>_<x>`` (``examples/*/*/layer_hooks.py``) of the tree, or at ``rev``."""
    if rev is None:
        return sorted(f"{fam}/{sub}" for fam in os.listdir(EXAMPLES) if os.path.isdir(os.path.join(EXAMPLES, fam))
                      for sub in os.listdir(os.path.join(EXAMPLES, fam))
                      if os.path.isfile(os.path.join(EXAMPLES, fam, sub, "layer_hooks.py")))
    out = _git("ls-tree", "-r", "--name-only", rev, "--", "examples/")
    return sorted(os.path.dirname(p.split("examples/", 1)[1]) for p in out.decode().split()
                  if p.endswith("/layer_hooks.py") and p.count("/") == 3)


def listing(rev=None):
    """What this tool materialises from the tree (or ``rev``): {"packages": {fw: [files]}, "shims": [...]}; with no
    rev, ``proven_only`` = what ``--proven`` adds (the retired harnesses and shims)."""
    out = {"rev": rev, "packages": {fw: sorted(sources(fw, rev)) for fw in FRAMEWORKS}, "shims": shims(rev)}
    if rev is None:
        out["proven_only"] = {"packages": {fw: list(RETIRED[fw]) for fw in FRAMEWORKS}, "shims": list(RETIRED_SHIMS)}
    return out


def write_shim(shim, task, rev=None, force=False):
    data = shim_bytes(shim, rev)
    dest = os.path.join(task, "layer_hooks.py")
    if os.path.isfile(dest) and _file_sha(dest) != _sha(data) and not force:
        raise VendorError(f"{dest} exists with other bytes (not overwritten; --force replaces it)")
    with open(dest, "wb") as fh:
        fh.write(data)
    return {"shim": shim, "dest": dest, "sha256": _sha(data)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fw", choices=FRAMEWORKS)
    ap.add_argument("--list", action="store_true", help="print every package file / shim it can write, then exit")
    ap.add_argument("--shim", help="<family>/<fw>_<x>: write examples/<shim>/layer_hooks.py to <task>/layer_hooks.py")
    ap.add_argument("--task", help="the task dir (dest = <task>/hooks)")
    ap.add_argument("--dest", help="the hooks dir to write / check")
    ap.add_argument("--check", action="store_true", help="compare only; exit 1 on a missing / differing file")
    ap.add_argument("--force", action="store_true", help="overwrite edited copies with the example bytes")
    ap.add_argument("--proven", action="store_true", help=f"the whole proven package (git rev {PROVEN_REV[:8]})")
    ap.add_argument("--rev", help="the package at this git rev (layer/examples layout of that rev)")
    ap.add_argument("--draft", action="store_true", help="+ the drafter extras (automatic for a --task whose meta is a "
                    "drafter task)")
    a = ap.parse_args(argv)
    rev = a.rev or (PROVEN_REV if a.proven else None)
    try:
        if a.list:
            print("VENDOR_HOOKS: " + json.dumps(listing(rev)))
            return 0
        if a.shim:
            if not a.task or a.dest or a.check:
                ap.error("--shim needs --task (and no --dest / --check)")
            print("VENDOR_HOOKS: " + json.dumps(write_shim(a.shim, os.path.abspath(a.task), rev, a.force)))
            return 0
        if not a.fw:
            ap.error("--fw is required (or --shim)")
        if bool(a.task) == bool(a.dest):
            ap.error("exactly one of --task T / --dest DIR")
        dest = os.path.abspath(a.dest or os.path.join(a.task, "hooks"))
        draft = bool(a.draft or (a.task and is_draft_task(os.path.abspath(a.task))))
        extra = {"draft": True} if draft else {}
        if a.check:
            st = check(a.fw, dest, rev, draft)
            print("VENDOR_HOOKS: " + json.dumps(dict(st, fw=a.fw, dest=dest, rev=rev,
                                                     ok=not (st["missing"] or st["differs"]), **extra)))
            return 1 if st["missing"] or st["differs"] else 0
        r = vendor(a.fw, dest, force=a.force, rev=rev, draft=draft)
        r.update(extra)
        r["mk_fields"] = write_fields(a.fw, dest, rev, a.force)
    except VendorError as exc:
        print(f"VENDOR_HOOKS: REFUSED {exc}", file=sys.stderr)
        return 1
    print("VENDOR_HOOKS: " + json.dumps(dict(r, fw=a.fw, dest=dest, rev=rev)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
