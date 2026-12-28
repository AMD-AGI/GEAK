#!/usr/bin/env python3
# One method copy (MKSLIM WP-A): the body of this tool is kernel-ut layer/examples/sglang/hooks/fw_sglang.py, executed
# in THIS module's namespace, so ``__file__`` (and every sibling loaded by path next to it) stays here.
# Differences from the former copy here: ``cap_eager_flags`` is re-bound below to OLD's dummy
# ``--model-path /nonexistent`` (kernel-ut's hook lint U-L3 made its copy relative; this tool keeps OLD's bytes of it).
import os as _os

_KUT_SRC = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "..", "..", "..",
                                           "e2e_workflow", "knowledge", "kernel_extraction_skills", "kernel-ut",
                                           "layer", "examples", "sglang", "hooks", "fw_sglang.py"))
with open(_KUT_SRC) as _fh:
    exec(compile(_fh.read(), _KUT_SRC, "exec", dont_inherit=True), globals())


def cap_eager_flags(parser=None):
    parser = parser if parser is not None else _parser()
    base = ["--model-path", "/nonexistent"]
    if accepts(parser, base + list(LEGACY_EAGER)):
        return "legacy", "launcher accepts --disable-cuda-graph"
    if accepts(parser, base + list(PHASE_EAGER)):
        return "per_phase", "launcher rejects --disable-cuda-graph, accepts the per-phase pair"
    return None, ("the installed sglang.launch_server accepts neither --disable-cuda-graph nor "
                  "--disable-decode-cuda-graph --disable-prefill-cuda-graph: no eager capture server")


CAPS["eager_flags"] = cap_eager_flags
