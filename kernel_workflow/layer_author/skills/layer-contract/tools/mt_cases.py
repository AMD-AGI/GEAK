#!/usr/bin/env python3
# One method copy (MKSLIM WP-A): the body of this tool is kernel-ut layer/examples/shared/hooks/mt_cases.py, executed
# in THIS module's namespace, so ``__file__`` (and every sibling loaded by path next to it) stays here.
# Differences from the former copy here: ``identity_problems`` reads the MT files from ``<task>/hooks/``
# (the kernel-ut task layout; was ``<task>/``; no layer_author caller).
import os as _os

_KUT_SRC = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "..", "..", "..",
                                           "e2e_workflow", "knowledge", "kernel_extraction_skills", "kernel-ut",
                                           "layer", "examples", "shared", "hooks", "mt_cases.py"))
with open(_KUT_SRC) as _fh:
    exec(compile(_fh.read(), _KUT_SRC, "exec", dont_inherit=True), globals())
