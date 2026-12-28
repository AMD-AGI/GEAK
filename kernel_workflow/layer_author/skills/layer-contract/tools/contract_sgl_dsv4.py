#!/usr/bin/env python3
# One copy (MKSLIM WP-D2b): the SGLang DeepSeek-V4 support of the draft is a labelled framework example,
# ``layer-contract/examples/sglang/dsv4_sglang_5d9c956f8e.py`` (written for SGLang 5d9c956f8e). This name stays for
# callers that import it (run-local copies of contract_draft); the body is the example's, executed in this namespace.
import os as _os

_EXAMPLE = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "examples", "sglang",
                         "dsv4_sglang_5d9c956f8e.py")
with open(_EXAMPLE) as _fh:
    exec(compile(_fh.read(), _EXAMPLE, "exec", dont_inherit=True), globals())
