"""The two python scripts layer_author.js has an agent run on FUSE_WORKSPACE (RESUME_DIRTY_PY: direct_resume's
uncommitted changes; TIMEOUT_TREE_PY: what a timed-out direct author left) only read that git repo.

They are called "read only", and the second one runs while the timed-out author may still be working in the
workspace. A plain ``git status`` is not read only: it refreshes ``.git/index`` when it can (it takes
``.git/index.lock`` and rewrites the file), and while it holds the lock a ``git add`` / ``git commit`` of the
author fails. Both scripts therefore call ``git --no-optional-locks``. Here each script is run for real on a
small repo under the temp dir whose index is stale (a tracked file touched, not changed: the state in which a
plain ``git status`` rewrites the index), and ``.git/index`` must be the same bytes with the same mtime
afterwards; then again with a ``.git/index.lock`` in place (another git process at work), which must neither
fail the script nor be removed.

How the scripts are taken from layer_author.js (``js_lines_const``): the test_layer_author.js harness evaluates the
file with node, which the python CI does not have, so the text is parsed. A script is declared as

    const NAME = [
      '<python line>',
      ...
    ].join('\\n');

The declaration must be found exactly once, every line between the brackets must be one single-quoted JS string
literal followed by a comma (nothing else: no comment, no concatenation, no template), and the closing line must
be exactly ``].join('\\n');``. Anything else raises here, so a change of that form fails this test instead of
letting it run a wrong or an empty script; the result must also compile as python and call git. JS escapes in the
literals are decoded (``\\\\``, ``\\'``, ``\\"``, ``\\n``, ``\\t``; any other escape raises).

Runs from ``layer/``: ``python3 -m pytest tests/test_layer_author_git_read_only.py`` (needs git, no torch).
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
LAYER_AUTHOR = os.path.join(os.path.dirname(_HERE), "layer_author.js")

_LINE = re.compile(r"^\s*'((?:[^'\\]|\\.)*)',\s*$")
_ESC = {"\\": "\\", "'": "'", '"': '"', "n": "\n", "t": "\t"}


def _unescape(lit, where):
    def one(m):
        if m.group(1) not in _ESC:
            raise ValueError(f"{where}: JS escape \\{m.group(1)} is not handled by this test")
        return _ESC[m.group(1)]
    return re.sub(r"\\(.)", one, lit)


def js_lines_const(name, path=LAYER_AUTHOR):
    """The python source of ``const <name> = ['...', ...].join('\\n');`` in layer_author.js (module docstring)."""
    with open(path, encoding="utf-8") as f:
        text = f.read().split("\n")
    head = f"const {name} = ["
    starts = [i for i, l in enumerate(text) if l.strip() == head]
    if len(starts) != 1:
        raise ValueError(f"{path}: {head!r} found {len(starts)} times, expected once")
    out = []
    for n, line in enumerate(text[starts[0] + 1:], starts[0] + 2):
        if line.strip() == "].join('\\n');":
            break
        m = _LINE.match(line)
        if not m:
            raise ValueError(f"{path}:{n}: {name} is no longer a list of single-quoted lines joined by "
                             f"'\\n' (update js_lines_const): {line!r}")
        out.append(_unescape(m.group(1), f"{path}:{n}"))
    else:
        raise ValueError(f"{path}: {name} has no closing ].join('\\n');")
    src = "\n".join(out)
    compile(src, name, "exec")
    if '"git"' not in src:
        raise ValueError(f"{path}: {name} does not call git: not the script this test is about")
    return src


def _env():
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_SYSTEM=os.devnull, GIT_CONFIG_NOSYSTEM="1",
               GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid",
               GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.invalid", LC_ALL="C")
    return env


def _git(ws, *args):
    return subprocess.run(["git", "-C", ws] + list(args), env=_env(), check=True, capture_output=True, text=True).stdout


def _snapshot(path):
    with open(path, "rb") as f:
        return os.stat(path).st_mtime_ns, f.read()


@unittest.skipUnless(shutil.which("git"), "needs git")
class GitReadOnlyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="mk_author_git_")
        self.addCleanup(self.tmp.cleanup)
        ws = self.ws = os.path.join(self.tmp.name, "workspace")
        os.makedirs(os.path.join(ws, "kernel_src"))
        self._write("kernel_src/mk_adapter.py", "prepared\n")
        self._write("notes.txt", "n\n")
        _git(ws, "init", "-q")
        _git(ws, "add", "-A")
        _git(ws, "commit", "-q", "-m", "prepare")
        self._write("kernel_src/mk_adapter.py", "kernel v1\n")
        _git(ws, "commit", "-q", "-am", "author: first kernel")
        # what the scripts report: one modified tracked file, one untracked file
        self._write("kernel_src/mk_adapter.py", "kernel v2, not committed\n")
        self._write("kernel_src/new.py", "x\n")
        # a stale index entry: notes.txt touched, same bytes -- the state in which `git status` rewrites the index
        os.utime(os.path.join(ws, "notes.txt"), ns=(1_500_000_000 * 10**9, 1_500_000_000 * 10**9))
        self.index = os.path.join(ws, ".git", "index")
        # the index file itself well in the past: any rewrite shows in its mtime
        os.utime(self.index, ns=(1_600_000_000 * 10**9, 1_600_000_000 * 10**9))

    def _write(self, rel, text):
        with open(os.path.join(self.ws, rel), "w") as f:
            f.write(text)

    def _run(self, name):
        p = subprocess.run([sys.executable, "-c", js_lines_const(name), self.ws], env=_env(),
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr)
        return json.loads(p.stdout)

    def _check(self, name, out):
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["problems"], [])
        self.assertEqual(sorted(out["dirty"]), ["?? kernel_src/new.py", "M kernel_src/mk_adapter.py"])
        if name == "TIMEOUT_TREE_PY":
            self.assertEqual((out["commits"], out["kernel_changed"], out["subject"]), (1, True, "author: first kernel"))
            self.assertEqual(out["head"], _git(self.ws, "--no-optional-locks", "rev-parse", "--short", "HEAD").strip())

    def test_the_fixture_is_one_where_a_plain_git_status_rewrites_the_index(self):
        """Without this the two tests below would pass on any script."""
        before = _snapshot(self.index)
        _git(self.ws, "status", "--porcelain")
        self.assertNotEqual(_snapshot(self.index), before)

    def test_the_scripts_leave_the_index_as_it_was(self):
        for name in ("RESUME_DIRTY_PY", "TIMEOUT_TREE_PY"):
            with self.subTest(script=name):
                before = _snapshot(self.index)
                self._check(name, self._run(name))
                self.assertEqual(_snapshot(self.index), before, f"{name} wrote .git/index")
                self.assertFalse(os.path.exists(self.index + ".lock"))

    def test_the_scripts_work_next_to_another_git_process_holding_the_index_lock(self):
        lock = self.index + ".lock"
        with open(lock, "w") as f:
            f.write("held by another git process")
        for name in ("RESUME_DIRTY_PY", "TIMEOUT_TREE_PY"):
            with self.subTest(script=name):
                before, held = _snapshot(self.index), _snapshot(lock)
                self._check(name, self._run(name))
                self.assertEqual(_snapshot(self.index), before, f"{name} wrote .git/index")
                self.assertEqual(_snapshot(lock), held, f"{name} touched .git/index.lock")

    def test_a_directory_that_is_not_a_repo_top_is_reported_not_raised(self):
        for name in ("RESUME_DIRTY_PY", "TIMEOUT_TREE_PY"):
            p = subprocess.run([sys.executable, "-c", js_lines_const(name), os.path.join(self.ws, "kernel_src")],
                               env=_env(), capture_output=True, text=True, timeout=120)
            out = json.loads(p.stdout)
            self.assertFalse(out["ok"])
            self.assertTrue(any("not the top of a git repo" in x for x in out["problems"]), out)


class ExtractionTest(unittest.TestCase):
    def test_both_scripts_are_found_and_every_git_call_goes_through_the_one_helper(self):
        for name in ("RESUME_DIRTY_PY", "TIMEOUT_TREE_PY"):
            src = js_lines_const(name)
            self.assertEqual(src.count('"git"'), 1, src)            # the helper; no second, unguarded call
            self.assertIn('["git","--no-optional-locks","-C",ws]', src)
            self.assertNotIn("GIT_OPTIONAL_LOCKS", src)             # one mechanism, the option

    def test_a_declaration_of_another_form_is_refused(self):
        with tempfile.TemporaryDirectory(prefix="mk_author_js_") as d:
            def js(body):
                p = os.path.join(d, "x.js")
                with open(p, "w") as f:
                    f.write(body)
                return p
            ok = js("const A_PY = [\n  'import subprocess',\n  'print(\"git\", \\'a\\\\\\\\b\\')',\n].join('\\n');\n")
            self.assertEqual(js_lines_const("A_PY", ok), "import subprocess\nprint(\"git\", 'a\\\\b')")
            for bad in ("const A_PY = [\n  'x=\"git\"' + y,\n].join('\\n');\n",          # concatenation
                        "const A_PY = [\n  'x=\"git\"',\n  // note\n].join('\\n');\n",    # a comment line
                        "const A_PY = [\n  'x=\"git\"',\n].join(' ');\n",                 # another join
                        "const A_PY = [\n  'x=1',\n].join('\\n');\n",                     # no git call
                        "const A_PY = [\n  'x=(\"git\"',\n].join('\\n');\n",              # not python
                        "const B_PY = [\n  'x=\"git\"',\n].join('\\n');\n"):              # not declared
                with self.assertRaises((ValueError, SyntaxError), msg=bad):
                    js_lines_const("A_PY", js(bad))


if __name__ == "__main__":
    unittest.main()
