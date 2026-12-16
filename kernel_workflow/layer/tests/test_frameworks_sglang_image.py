"""Every SGLang internal name the v1 tree reads exists in the installed SGLang (GUIDE section 6).

Run inside the SGLang image (sgldev-main); skipped where sglang is not importable (the vLLM container).
Each module that touches SGLang lists what it reads in a ``SGLANG_READS`` dict
``{"module": ["Attr", "Class.attr", ...]}`` (alternatives as tuples: ``framework_reads.py``); this test resolves every
entry with ``framework_reads.resolve``.
A name that moved or was renamed in a newer SGLang fails here, on CPU, instead of inside a GPU leg.
"""

import importlib
import importlib.util
import os
import sys
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)

try:
    HAVE_SGLANG = importlib.util.find_spec("sglang") is not None
except (ImportError, ValueError):
    HAVE_SGLANG = False

# the v1 modules that declare SGLANG_READS (loaded by path: some are vendored task files)
READERS = ("frameworks.py", "cases_sglang.py", "layer_capture_sglang.py", "prefix_live_sglang.py", "fw_sglang.py")


def _reads():
    out = {}
    for f in READERS:
        path = os.path.join(_SCRIPTS, f)
        if not os.path.isfile(path):
            continue
        spec = importlib.util.spec_from_file_location(f"_reads_{f[:-3]}", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod          # dataclasses resolve their module through sys.modules
        spec.loader.exec_module(mod)
        for var in sorted(v for v in vars(mod) if v == "SGLANG_READS" or v.startswith("SGLANG_READS_")):
            for m, names in (getattr(mod, var) or {}).items():
                out.setdefault(m, set()).update(names)
    return out


@unittest.skipUnless(HAVE_SGLANG, "sglang not installed here (run in the SGLang image)")
class SglangReadsTest(unittest.TestCase):
    def setUp(self):
        # Scoped: the tests set HIP_VISIBLE_DEVICES="" for the importers; it must not outlive the test.
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)

    def test_every_name_exists(self):
        """Every declared name resolves (``framework_reads.resolve``: alternatives, optional probes, signatures,
        declared fields and CLI entries; the same resolver as the vLLM inventory), listing ALL missing at once."""
        import framework_reads as FR
        os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
        reads, _ = FR.declared("sglang", _SCRIPTS)
        self.assertTrue(reads, "no SGLANG_READS found")
        self.assertEqual(FR.resolve(reads), [])

    def test_the_loaded_lists_are_the_declared_ones(self):
        """The module-level SGLANG_READS the modules hold (loaded by path) are what framework_reads parses."""
        import framework_reads as FR
        os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
        declared, _ = FR.declared("sglang", _SCRIPTS)
        self.assertEqual({m: set(v) for m, v in declared.items()}, _reads())


class DeclaredTest(unittest.TestCase):
    def test_frameworks_declares_its_reads(self):
        reads = _reads()
        self.assertIn("sglang.srt.server_args", reads)
        self.assertIn("ServerArgs.add_cli_args", reads["sglang.srt.server_args"])


if __name__ == "__main__":
    unittest.main()
