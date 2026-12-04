#!/usr/bin/env python3
"""Which serving framework this image runs, and its identity (fw_port A, DESIGN.md §1.1). Run it INSIDE the image.

    fw_detect.py [--framework-src DIR] [--src-commit C] [--out detect.json]

``detect()`` -> ``{schema, name, version, commit, src_commit, src_commit_source, image_digest, launcher, eager_flags,
python, packages, installed, ambiguous, note}``:

- ``name``: the registered framework whose distribution is installed (``importlib.metadata``; vLLM first, then
  SGLang: the rule of ver_robust's ``compat_nightly.sh``). Both installed -> ``ambiguous`` (an explicit
  ``--framework`` decides); none -> ``name: None`` (CPU tooling).
- ``version`` / ``commit`` / ``src_commit`` / ``src_commit_source`` / ``image_digest``: the same strings and the same
  precedence as ``framework_compat.versions`` (and therefore as ``freeze_plan.framework_info`` and the V3 guard, which
  compare the installed ``importlib.metadata`` version): ``--src-commit`` > ``--framework-src`` HEAD > the git
  checkout holding the package > the wheel's ``+g<hash>``.
- ``launcher``: the start-command shape of the capture server (``vllm serve`` | ``python3 -m sglang.launch_server``)
  and ``eager_flags``: what makes it eager on THIS launcher (feature detection, never a version compare).

Record only. Callers (freeze_plan, freeze_layer init) use :func:`resolve_name` to apply "explicit --framework wins;
disagreement with the detected framework is an error". ``MK_FW_DETECT=off`` skips detection (old behaviour).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = "mk.detect/1"
# detection order: (registered name, distribution, top-level module)
CANDIDATES = (("vllm", "vllm", "vllm"), ("sglang", "sglang", "sglang"))


def _here():
    if HERE not in sys.path:
        sys.path.insert(0, HERE)


def enabled(env=None):
    """False when ``MK_FW_DETECT`` is ``off`` / ``0`` / ``false`` (CPU tooling and tests that build tasks of a framework
    other than the one installed)."""
    v = str((env if env is not None else os.environ).get("MK_FW_DETECT", "")).strip().lower()
    return v not in ("off", "0", "false", "no")


def _dist_version(dist):
    try:
        from importlib import metadata
        return metadata.version(dist)
    except Exception:  # noqa: BLE001
        return None


def installed(dist_version=_dist_version):
    """``[(name, version)]`` of the registered frameworks whose distribution is installed, in detection order."""
    out = []
    for name, dist, _mod in CANDIDATES:
        v = dist_version(dist)
        if v:
            out.append((name, v))
    return out


def _git_head(path):
    try:
        r = subprocess.run(["git", "-c", "safe.directory=*", "-C", path, "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    out = r.stdout.strip()
    return out if r.returncode == 0 and len(out) >= 7 else ""


def _package_dir(module):
    import importlib.util as U
    try:
        spec = U.find_spec(module)
    except (ImportError, ValueError):
        return None
    locs = list(spec.submodule_search_locations or []) if spec is not None else []
    return os.path.abspath(locs[0]) if locs else None


def source_commit(name, version, src_commit=None, framework_src=None, git_head=_git_head, package_dir=_package_dir):
    """``(commit, source)``: framework_compat.source_commit's precedence (same strings)."""
    if src_commit:
        return src_commit, "--src-commit"
    if framework_src:
        c = git_head(framework_src)
        if c:
            return c, f"git HEAD of {framework_src}"
    d = package_dir(name)
    if d:
        c = git_head(d)
        if c:
            return c, f"git HEAD of the checkout holding {d}"
    m = re.search(r"\+g([0-9a-f]{7,40})", version or "")
    if m:
        return m.group(1), "the installed wheel's +g hash (no source checkout in the image)"
    return "", "unknown"


def launcher(name, which=shutil.which):
    """The capture-server start command shape of the installed framework."""
    if name == "vllm":
        return ["vllm", "serve"] if which("vllm") else ["python3", "-m", "vllm.entrypoints.openai.api_server"]
    if name == "sglang":
        return ["python3", "-m", "sglang.launch_server"]
    return []


def eager_flags(name):
    """The flags that make the capture server eager on this launcher (``frameworks.sglang_eager_flags`` feature
    detection for SGLang; vLLM ``--enforce-eager``). An error is recorded, not raised."""
    if name == "vllm":
        return ["--enforce-eager"], ""
    if name == "sglang":
        _here()
        try:
            import frameworks as F
            return list(F.sglang_eager_flags()), ""
        except Exception as exc:  # noqa: BLE001
            return [], f"{type(exc).__name__}: {str(exc)[:300]}"
    return [], ""


def detect(src_commit=None, framework_src=None, dist_version=_dist_version, packages=True):
    """The detection record (module docstring)."""
    inst = installed(dist_version)
    rec = {"schema": SCHEMA, "name": None, "version": "", "commit": "", "src_commit": "", "src_commit_source": "",
           "image_digest": os.environ.get("IMAGE_DIGEST", ""), "launcher": [], "eager_flags": [],
           "python": platform.python_version(), "packages": {}, "installed": [n for n, _ in inst],
           "ambiguous": len(inst) > 1, "note": ""}
    if not inst:
        rec["note"] = "no registered framework (vllm, sglang) is installed in this environment"
        return rec
    name, version = inst[0]
    if rec["ambiguous"]:
        rec["note"] = (f"several frameworks are installed ({', '.join(n for n, _ in inst)}): pass --framework; "
                       f"{name} is reported")
    m = re.search(r"\+g([0-9a-f]{7,40})", version)
    sc, how = source_commit(name, version, src_commit, framework_src)
    flags, err = eager_flags(name)
    rec.update(name=name, version=version, commit=m.group(1) if m else version, src_commit=sc,
               src_commit_source=how, launcher=launcher(name), eager_flags=flags)
    if err:
        rec["eager_flags_error"] = err
    if packages:
        _here()
        try:
            import frameworks as F
            rec["packages"] = F.installed_packages()
        except Exception as exc:  # noqa: BLE001
            rec["packages_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    return rec


class DetectMismatch(SystemExit):
    """Explicit framework and detected framework disagree (exit 2 with both names)."""

    def __init__(self, msg):
        super().__init__(msg)
        self.code = 2


def resolve_name(explicit, info_name=None, det=None, default="vllm"):
    """The framework name a Freeze uses. ``explicit`` (``--framework``) wins, then ``info_name``
    (``--framework-info.name``), then the detected one, then ``default``. A given name that disagrees with an
    unambiguous detection whose framework is the only one installed raises :class:`DetectMismatch`: the task would be
    frozen for a framework this image does not run. ``det`` None / name None (detection off, nothing installed) ->
    no check."""
    given = str(explicit or info_name or "").strip().lower()
    det = det or {}
    dn = det.get("name")
    if given:
        if dn and given != dn and given not in (det.get("installed") or []):
            raise DetectMismatch(
                f"framework {given!r} requested, but this image runs {dn} {det.get('version', '')} "
                f"(detected by fw_detect; installed: {', '.join(det.get('installed') or []) or 'none'}): "
                "freeze in an image of the requested framework, or drop the explicit framework")
        return given
    if dn:
        if det.get("ambiguous"):
            raise DetectMismatch(f"several frameworks are installed ({', '.join(det.get('installed') or [])}): "
                                 "pass --framework")
        return dn
    return default


def write(path, rec):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(rec, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--framework-src", default="")
    ap.add_argument("--src-commit", default="")
    ap.add_argument("--framework", default="", help="explicit framework: checked against the detection")
    ap.add_argument("--out", default="", help="write the record here (else stdout only)")
    a = ap.parse_args(argv)
    rec = detect(a.src_commit or None, a.framework_src or None)
    if a.out:
        write(a.out, rec)
    print(json.dumps(rec, indent=2, sort_keys=True))
    resolve_name(a.framework, det=rec)
    return 0 if rec["name"] else 1


if __name__ == "__main__":
    sys.exit(main())
