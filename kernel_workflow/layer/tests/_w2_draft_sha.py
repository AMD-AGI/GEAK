#!/usr/bin/env python3
"""W2 byte-identity helper (test_contract_identify.DraftByteIdentityTest): run ``contract_draft.draft`` of the
scripts dir given (the tree under test, or a pre-W2 tree to regenerate the golden) on a copy of a fixture task and
print ``{"env": ..., "files": {name: sha256}}`` of every file the draft wrote.

    python3 _w2_draft_sha.py <scripts dir> <fixture task dir> <model dir> <work dir>

Hermetic: the task copy's ``meta.model_path`` is the fixture model dir (config.json only), ``MK_VLLM_SRC`` an empty
dir (no model source), no installed package is read (``source_roots`` / ``_installed_version`` /
``_image_package`` return nothing, ``IMAGE_DIGEST`` unset). The one environment fact left is whether torch imports
(the attention ref family needs it), so ``env`` names it and the golden is keyed by it."""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import sys


def main(scripts, fixture, model, work):
    task = os.path.join(work, os.path.basename(fixture.rstrip("/")))
    out = os.path.join(work, "contract")
    shutil.copytree(fixture, task)
    meta_p = os.path.join(task, "meta.json")
    meta = json.load(open(meta_p))
    meta["model_path"] = model
    with open(meta_p, "w") as fh:
        json.dump(meta, fh, indent=1)
    nosrc = os.path.join(work, "nosrc")
    os.makedirs(nosrc, exist_ok=True)
    os.environ["MK_VLLM_SRC"] = nosrc
    os.environ.pop("IMAGE_DIGEST", None)
    sys.dont_write_bytecode = True
    sys.path.insert(0, scripts)
    import contract_draft as CD
    CD.source_roots = lambda: {}
    CD._installed_version = lambda dist: None
    CD._image_package = lambda pkg: None
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        r = CD.draft(task, out)
    files = {}
    for f in sorted(os.listdir(out)):
        with open(os.path.join(out, f), "rb") as fh:
            files[f] = hashlib.sha256(fh.read()).hexdigest()
    env = "torch" if importlib.util.find_spec("torch") is not None else "no_torch"
    print(json.dumps({"env": env, "files": files, "table_unresolved": r.get("table_unresolved"),
                      "stderr": err.getvalue().splitlines()}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
