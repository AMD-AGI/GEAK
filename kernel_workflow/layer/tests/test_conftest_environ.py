"""The conftest safety net: a module's os.environ changes (even from a failing setUpClass) do not reach the next."""

import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_CONFTESTS = (os.path.join(_HERE, "conftest.py"),
              os.path.join(os.path.dirname(_HERE), "runtime", "tests", "conftest.py"))

LEAKER = '''
import os
import unittest


class Leaks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["HIP_VISIBLE_DEVICES"] = ""
        os.environ["MK_CONFTEST_PROBE"] = "changed"
        os.environ.pop("MK_CONFTEST_KEEP", None)
        raise RuntimeError("setUpClass fails after changing the env")

    def test_never_runs(self):
        pass


def test_plain_leak():
    os.environ["MK_CONFTEST_PLAIN"] = "1"
'''

CHECKER = '''
import os
import unittest


class Clean(unittest.TestCase):
    def test_env_restored(self):
        self.assertNotIn("HIP_VISIBLE_DEVICES", os.environ)
        self.assertNotIn("MK_CONFTEST_PLAIN", os.environ)
        self.assertEqual(os.environ.get("MK_CONFTEST_PROBE"), "orig")
        self.assertEqual(os.environ.get("MK_CONFTEST_KEEP"), "kept")
'''


class ConftestEnvironTest(unittest.TestCase):
    def test_env_restored_between_modules(self):
        for conftest in _CONFTESTS:
            with self.subTest(conftest=conftest), tempfile.TemporaryDirectory() as tmp:
                shutil.copy(conftest, os.path.join(tmp, "conftest.py"))
                with open(os.path.join(tmp, "test_a_leaks.py"), "w") as fh:
                    fh.write(textwrap.dedent(LEAKER))
                with open(os.path.join(tmp, "test_b_checks.py"), "w") as fh:
                    fh.write(textwrap.dedent(CHECKER))
                env = dict(os.environ, MK_CONFTEST_PROBE="orig", MK_CONFTEST_KEEP="kept",
                           PYTHONDONTWRITEBYTECODE="1")
                env.pop("HIP_VISIBLE_DEVICES", None)
                env.pop("MK_CONFTEST_PLAIN", None)
                p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                                    "-p", "no:randomly", "test_a_leaks.py", "test_b_checks.py"],
                                   cwd=tmp, env=env, capture_output=True, text=True, timeout=300)
                out = p.stdout + p.stderr
                self.assertIn("1 error", out, out[-3000:])               # the leaker's setUpClass
                self.assertNotIn("test_env_restored FAILED", out)
                self.assertRegex(out, r"\b2 passed\b", out[-3000:])       # plain leak + checker


if __name__ == "__main__":
    unittest.main()
