"""K2: every generated / template entry file of a kernel_src finds its kernel_src by the one canonical locator
(fuse_gate.KS_LOCATE): its own dir when that holds mk_runtime/__init__.py, else MK_TASK_DIR/kernel_src, else
../kernel_src.

  * a flat copy (dir not named kernel_src, no MK_TASK_DIR, an unrelated MK_TASK_DIR) imports from its own dir;
  * a file copied alone into an overlay (the harness's _cand_overlay/) still resolves MK_TASK_DIR/kernel_src;
  * inside <T>/kernel_src (also mp_harness.seed_task's symlinked one) _KS is the legacy rule's string.

Each case runs in a fresh python (PYTHONSAFEPATH=1, cwd elsewhere), the file loaded by path."""

import ast
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.join(os.path.dirname(_HERE), "scripts")
sys.path.insert(0, _SCRIPTS)

import freeze_layer as FL  # noqa: E402
import fuse_gate as FG  # noqa: E402
import handback as HB  # noqa: E402

sys.path.insert(0, _HERE)
import test_handback as TH  # noqa: E402
import test_mk_guard as MG  # noqa: E402

TEMPLATES = os.path.join(os.path.dirname(_HERE), "knowledge", "op_templates")

LOAD = r'''
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location(sys.argv[2], sys.argv[1])
mod = importlib.util.module_from_spec(spec)
sys.modules[sys.argv[2]] = mod
err = None
try:
    spec.loader.exec_module(mod)
except BaseException as e:
    err = f"{type(e).__name__}: {e}"
ms = sys.modules.get("mk_stages")
print(json.dumps({"KS": mod.__dict__.get("_KS"), "kernel_src": mod.__dict__.get("_kernel_src"), "error": err,
                  "path0": sys.path[0], "RUN": sorted(ms.RUN) if ms is not None and hasattr(ms, "RUN") else None}))
'''


def _w(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)


def legacy(path, env_task):
    """What the pre-K2 rule gave for a file at ``path``."""
    return os.path.join(env_task or os.path.dirname(os.path.dirname(os.path.abspath(path))), "kernel_src")


def header_src(path):
    """``import os, sys`` + the locator statements of a template's mk_stage.py (the rest needs torch / flydsl)."""
    with open(path) as fh:
        tree = ast.parse(fh.read())
    keep = []
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("_HERE", "_KS", "_kernel_src")
                                             for t in n.targets):
            keep.append(n)
        elif isinstance(n, ast.If) and "sys.path" in ast.unparse(n):
            keep.append(n)
            break
    return "import os\nimport sys\n\n" + "\n".join(ast.unparse(n) for n in keep) + "\n"


class LocateBase(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="k2_locate_")
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        self.cwd = os.path.join(self.d, "cwd")
        os.makedirs(self.cwd)

    def load(self, path, env_task=None, name="probe_mod"):
        env = {k: v for k, v in os.environ.items() if k not in ("MK_TASK_DIR", "PYTHONPATH")}
        env.update(PYTHONSAFEPATH="1", PYTHONDONTWRITEBYTECODE="1")
        if env_task is not None:
            env["MK_TASK_DIR"] = env_task
        p = subprocess.run([sys.executable, "-c", LOAD, path, name], capture_output=True, text=True, cwd=self.cwd,
                           env=env, timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr)
        return json.loads(p.stdout.strip().splitlines()[-1])

    def kernel_src(self, root, marker=True):
        if marker:
            _w(os.path.join(root, "mk_runtime", "__init__.py"), "")
        return root

    def assert_sites(self, src, fname):
        """``src`` (a file text whose locator runs before anything that may fail) in the three placements."""
        # 1. flat: a dir not named kernel_src, no env -- and an unrelated MK_TASK_DIR does not redirect it
        flat = self.kernel_src(os.path.join(self.d, "deploy", "mk_csa"))
        _w(os.path.join(flat, fname), src)
        for env in (None, os.path.join(self.d, "some_other_task")):
            with self.subTest(case="flat", env=env):
                got = self.load(os.path.join(flat, fname), env)
                self.assertEqual(got["KS"], flat)
                self.assertEqual(got["path0"], flat)
        # 2. overlay: the file copied alone next to a sitecustomize -> MK_TASK_DIR/kernel_src (legacy branch)
        task = os.path.join(self.d, "T")
        self.kernel_src(os.path.join(task, "kernel_src"))
        ov = os.path.join(task, "_cand_overlay", fname)
        _w(ov, src)
        other = os.path.join(self.d, "T2")
        for env in (task, other, None):
            with self.subTest(case="overlay", env=env):
                got = self.load(ov, env)
                self.assertEqual(got["KS"], legacy(ov, env))
                self.assertEqual(got["KS"], os.path.join(env or task, "kernel_src"))
        # 3. inside <T>/kernel_src: the legacy string, env set to T or unset
        inside = os.path.join(task, "kernel_src", fname)
        _w(inside, src)
        for env in (task, None):
            with self.subTest(case="in-task", env=env):
                self.assertEqual(self.load(inside, env)["KS"], legacy(inside, env))
        # 4. mp_harness.seed_task: <seed>/kernel_src -> <task>/<pb.dir>; MK_TASK_DIR = the seed
        sd = self.kernel_src(os.path.join(task, "perf_seed"))
        _w(os.path.join(sd, fname), src)
        seed = os.path.join(self.d, "seed")
        os.makedirs(seed)
        os.symlink(sd, os.path.join(seed, "kernel_src"))
        via = os.path.join(seed, "kernel_src", fname)
        with self.subTest(case="seed symlink"):
            got = self.load(via, seed)
            self.assertEqual(got["KS"], legacy(via, seed))
            self.assertEqual(got["KS"], os.path.join(seed, "kernel_src"))


class GeneratedSitesTest(LocateBase):
    def test_mk_stages_flat_import_with_stub_stage_modules(self):
        """test_fuse_gate's mk_stages.py, flat, no env: RUN imports the stage entries from its own dir."""
        src = FG.STAGES_SRC.format(kind="k", imports="from mk_stage_norm import run as _norm  # noqa: E402\n"
                                                     "from mk_stage_proj import run as _proj  # noqa: E402",
                                   entries="    'norm': _norm,\n    'proj': _proj,")
        flat = self.kernel_src(os.path.join(self.d, "flat_ks"))
        _w(os.path.join(flat, "mk_stages.py"), src)
        for sid in ("norm", "proj"):
            _w(os.path.join(flat, f"mk_stage_{sid}.py"), "def run(layer, **inputs):\n    return ()\n")
        got = self.load(os.path.join(flat, "mk_stages.py"), name="mk_stages")
        self.assertIsNone(got["error"])
        self.assertEqual((got["KS"], got["RUN"]), (flat, ["norm", "proj"]))
        self.assert_sites(src, "mk_stages.py")

    def test_l0_shim(self):
        """The L0 shim, also copied alone into the stage harness's overlay, still resolves MK_TASK_DIR/kernel_src."""
        self.assert_sites(FG.L0_SHIM.format(sid="norm"), "mk_stage.py")

    def test_freeze_stub(self):
        self.assert_sites(FL.render_stub("m.x:L"), "mk_adapter.py")

    def test_canonical_text(self):
        for name, src in (("STAGES_SRC", FG.STAGES_SRC.format(kind="k", imports="", entries="")),
                          ("L0_SHIM", FG.L0_SHIM.format(sid="a")), ("render_stub", FL.render_stub("m.x:L"))):
            with self.subTest(site=name):
                code = "".join(ln for ln in FG.KS_LOCATE.splitlines(keepends=True) if not ln.startswith("#"))
                self.assertIn(code, src)
                self.assertEqual(HB.locator_problems(src, name), [])


class TemplateHeaderTest(LocateBase):
    def templates(self):
        got = sorted(glob.glob(os.path.join(TEMPLATES, "*", "mk_stage.py")))
        self.assertEqual(len(got), 11)
        return got

    def test_every_template_carries_the_canonical_header(self):
        canon = [ast.dump(n) for n in ast.parse(FG.KS_LOCATE).body] + [ast.dump(ast.parse("_kernel_src = _KS").body[0])]
        for path in self.templates():
            with self.subTest(template=os.path.basename(os.path.dirname(path))):
                with open(path) as fh:
                    text = fh.read()
                self.assertNotIn("_task_dir", text)
                self.assertEqual(HB.locator_problems(text, path), [])
                tree = ast.parse(text)
                i = next(k for k, n in enumerate(tree.body) if isinstance(n, ast.Assign)
                         and getattr(n.targets[0], "id", None) == "_HERE")
                got = [ast.dump(n) for n in tree.body[i:i + 3]]
                # _HERE, _KS, _kernel_src = _KS, then the guarded insert of _kernel_src
                self.assertEqual(got, canon[:2] + canon[3:])
                self.assertEqual(ast.unparse(tree.body[i + 3]),
                                 "if _kernel_src not in sys.path:\n    sys.path.insert(0, _kernel_src)")

    def test_template_header_resolves(self):
        path = self.templates()[0]
        src = header_src(path)
        self.assert_sites(src, "mk_stage.py")
        flat = os.path.join(self.d, "deploy", "mk_csa", "mk_stage.py")
        got = self.load(flat)
        self.assertEqual(got["KS"], got["kernel_src"])

    def test_template_version_moved_with_the_header(self):
        """The fill sha covers mk_stage.py: K2 is recorded in each provenance.json at the new version."""
        for path in self.templates():
            d = os.path.dirname(path)
            with open(os.path.join(d, "provenance.json")) as fh:
                prov = json.load(fh)
            hist = prov.get("changes") or prov.get("changed") or []
            k2 = [c for c in hist if c.get("item") == "K2"]
            with self.subTest(template=os.path.basename(d)):
                self.assertEqual(len(k2), 1)
                self.assertEqual(k2[0]["version"], prov["version"])
                self.assertEqual(max(c["version"] for c in hist), prov["version"])


LEGACY_ADAPTER = """\"\"\"Candidate adapter (installed before K2).\"\"\"
import os
import sys

_KS = os.path.join(os.environ.get("MK_TASK_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "kernel_src")
if _KS not in sys.path:
    sys.path.insert(0, _KS)

from mk_runtime import guard  # noqa: E402
from toyfw.layer import ToyLayer as _Base  # noqa: E402


class MkToyLayer(_Base):
    def forward(self, x):
        if not guard.admit(self, _KS, lambda: {}):
            return super().forward(x)
        return x
"""
LEGACY_STAGE = """\"\"\"op template launcher (filled before K2).\"\"\"

import os
import sys

# The candidate overlay copies THIS file alone next to its sitecustomize.
_task_dir = os.environ.get("MK_TASK_DIR") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_kernel_src = os.path.join(_task_dir, "kernel_src")
if _kernel_src not in sys.path:
    sys.path.insert(0, _kernel_src)

from stage_norm import NORM  # noqa: E402,F401
"""


class LocatorAstTest(unittest.TestCase):
    def test_canonical_forms_pass_and_others_fail(self):
        ok = ["import os, sys\n" + FG.KS_LOCATE,
              "import os, sys\n_KS = os.path.dirname(os.path.abspath(__file__))\nsys.path.insert(0, _KS)\n",
              "import os, sys\n" + FG.KS_LOCATE + "_kernel_src = _KS\nsys.path.append(_kernel_src)\n",
              "import sys\n\ndef f(p):\n    sys.path.insert(0, p)\n",          # inside a function: not looked at
              TH.ADAPTER]
        for src in ok:
            with self.subTest(src=src[-60:]):
                self.assertEqual(HB.locator_problems(src, "x.py"), [])
        bad = [LEGACY_ADAPTER, LEGACY_STAGE, FL.render_stub("m.x:L").replace("_HERE if", "_HERE if False and"),
               "import sys\nsys.path.insert(0, '/opt/kernels')\n",
               "import os, sys\n" + FG.KS_LOCATE + "sys.path.insert(1, _KS)\n",
               "import os, sys\n" + FG.KS_LOCATE + "_HERE = '/elsewhere'\n",
               "import sys\nsys.path = ['/x'] + sys.path\n",
               "import sys\ntry:\n    sys.path.extend(['/x'])\nexcept Exception:\n    pass\n"]
        for src in bad:
            with self.subTest(src=src[-60:]):
                self.assertNotEqual(HB.locator_problems(src, "x.py"), [])

    def test_rewrite_is_deterministic_and_reversible(self):
        for src in (LEGACY_ADAPTER, LEGACY_STAGE, LEGACY_ADAPTER.replace("\n", "\r\n"),
                    FL.render_stub("m.x:L").replace(
                        FL.render_stub("m.x:L")[FL.render_stub("m.x:L").index("_HERE ="):
                                                FL.render_stub("m.x:L").index("if _KS not")],
                        '_KS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kernel_src")\n')):
            with self.subTest(src=src[:40]):
                self.assertNotEqual(HB.locator_problems(src, "x.py"), [])
                new, spans, warnings = HB.rewrite_locator(src)
                self.assertEqual(warnings, [])
                self.assertEqual(len(spans), 1)
                self.assertEqual(HB.locator_problems(new, "x.py"), [])
                self.assertEqual(HB.revert_locator(new, spans), src)
                self.assertEqual(HB.rewrite_locator(src), (new, spans, []))
                self.assertEqual(HB.rewrite_locator(new), (new, [], []))       # canonical: left alone
        new, _, _ = HB.rewrite_locator(LEGACY_STAGE)
        self.assertIn("_KS = (_HERE if", new)
        self.assertIn("_kernel_src = _KS\nif _kernel_src not in sys.path:", new)
        self.assertNotIn("_task_dir", new)

    def test_rewrite_counts_lines_as_ast_does(self):
        # str.splitlines also breaks on a form feed (and \\x0b \\x1c-\\x1e \\x85 \\u2028 \\u2029); ast does not
        for ch in ("\x0c", "\x0b", "\x1c", "\x85", "\u2028"):
            for legacy_ks in (LEGACY_ADAPTER[LEGACY_ADAPTER.index("_KS = "):LEGACY_ADAPTER.index("if _KS")],
                              '_KS = os.path.join(os.environ.get("MK_TASK_DIR") or os.path.dirname('
                              'os.path.dirname(os.path.abspath(__file__))), "kernel_src")\n'):
                src = f'"""doc{ch}page"""\nimport os, sys\nX = 1\n{legacy_ks}Y = _KS\n'
                with self.subTest(ch=hex(ord(ch)), lines=legacy_ks.count("\n")):
                    new, spans, warnings = HB.rewrite_locator(src)
                    self.assertEqual(warnings, [])
                    self.assertEqual(len(spans), 1)
                    self.assertEqual(spans[0]["line"], 4)
                    self.assertEqual(spans[0]["text"], legacy_ks)
                    ast.parse(new)
                    self.assertIn("\nX = 1\n", new)                          # the statement in between is kept
                    self.assertNotIn("MK_TASK_DIR\") or os.path.dirname(os.path.dirname", new)
                    self.assertTrue(new.startswith(f'"""doc{ch}page"""\nimport os, sys\nX = 1\n# kernel_src'))
                    self.assertTrue(new.endswith(")\nY = _KS\n"))
                    self.assertEqual(HB.revert_locator(new, spans), src)
                    self.assertEqual(HB.rewrite_locator(src), (new, spans, []))
                    self.assertEqual(HB.rewrite_locator(new), (new, [], []))

    def test_task_dir_read_elsewhere_is_left_with_a_warning(self):
        src = LEGACY_STAGE + "\nprint(_task_dir)\n"
        new, spans, warnings = HB.rewrite_locator(src, "kernel_src/mk_stage_x.py")
        self.assertEqual((new, spans), (src, []))
        self.assertIn("_task_dir is read elsewhere", warnings[0])


class DeliveryTest(TH.HandbackBase):
    """pack of an old install (legacy locators): the copy is rewritten, the rewrite recorded, check reverts it."""

    FW = TH.GuardHandbackTest.FW

    def setUp(self):
        super().setUp()
        self.meta["framework"] = dict(self.FW)
        TH._w(os.path.join(self.task, "meta.json"), self.meta)
        ks = self.ks = os.path.join(self.task, "kernel_src")
        TH._w(os.path.join(ks, "mk_guard.json"), {"schema": "mk.guard/1", "framework": dict(self.FW),
                                                 "tensors": {}, "weights": []})
        shutil.copytree(FG.SS.RUNTIME_DIR, os.path.join(ks, "mk_runtime"), ignore=shutil.ignore_patterns("__pycache__"))
        TH._w(os.path.join(ks, "mk_adapter.py"), LEGACY_ADAPTER)
        TH._w(os.path.join(ks, "mk_stage_norm.py"), LEGACY_STAGE)
        TH._w(os.path.join(ks, "stage_norm.py"), "NORM = 1\n")
        self.gated = self.install_winner()

    def packed(self):
        before = {rel: HB._sha(os.path.join(self.task, rel)) for rel in HB._files(self.task)}
        r = self.pack()
        self.assertTrue(r["ok"], r["problems"])
        self.assertEqual(before, {rel: HB._sha(os.path.join(self.task, rel)) for rel in HB._files(self.task)})
        return r

    def rehash(self, ut=None):
        """ut_result.json (``ut`` updates, kernel_src sha of now) and handback.json re-recorded to match the tree."""
        up = os.path.join(self.out, "ut_result.json")
        u = dict(TH._r(up), kernel_src_sha256=FG.tree_sha(os.path.join(self.out, "kernel_src")), **(ut or {}))
        TH._w(up, u)
        p = os.path.join(self.out, "handback.json")
        man = TH._r(p)
        for k in ("delivery_rewrite", "gated_kernel_src_sha256"):
            if k in u:
                man[k] = u[k]
            else:
                man.pop(k, None)
        man["files"] = {rel: HB._sha(os.path.join(self.out, rel)) for rel in HB._files(self.out) if rel != "handback.json"}
        TH._w(p, man)

    def problems(self):
        c = self.check()
        self.assertFalse(c["ok"])
        return " ".join(c["problems"])

    def test_pack_rewrites_the_legacy_locators_and_check_passes(self):
        r = self.packed()
        delivered = FG.tree_sha(os.path.join(self.out, "kernel_src"))
        self.assertNotEqual(delivered, self.gated)
        self.assertEqual((r["kernel_src_sha256"], r["gated_kernel_src_sha256"]), (delivered, self.gated))
        self.assertEqual(r["delivery_rewrite"], ["mk_adapter.py", "mk_stage_norm.py"])
        ut, man = TH._r(os.path.join(self.out, "ut_result.json")), TH._r(os.path.join(self.out, "handback.json"))
        for doc in (ut, man):
            self.assertEqual(doc["kernel_src_sha256"], delivered)
            self.assertEqual(doc["gated_kernel_src_sha256"], self.gated)
            self.assertEqual(doc["delivery_rewrite"]["rule"], HB.REWRITE_RULE)
        files = ut["delivery_rewrite"]["files"]
        self.assertEqual(sorted(files), ["mk_adapter.py", "mk_stage_norm.py"])
        self.assertEqual(files["mk_adapter.py"]["before_sha256"], HB._sha(os.path.join(self.ks, "mk_adapter.py")))
        self.assertEqual(files["mk_adapter.py"]["after_sha256"], HB._sha(os.path.join(self.out, "kernel_src", "mk_adapter.py")))
        self.assertIn("os.environ.get(\"MK_TASK_DIR\")", files["mk_adapter.py"]["original"][0]["text"])
        c = self.check()
        self.assertTrue(c["ok"], c["problems"])
        fl = c["flat_import"]
        self.assertEqual((fl["KS"]["mk_adapter"], fl["KS"]["mk_stage_norm"]), ("<flat>", "<flat>"))
        self.assertEqual(fl["sys_path_by"], "adapter")
        self.assertTrue(fl["modules"]["mk_stage_norm"]["ok"])
        self.assertTrue(fl["modules"]["mk_runtime.guard"]["ok"])
        self.assertEqual(fl["outside"], {})
        # an unrelated MK_TASK_DIR in the checker's env changes nothing
        with mock.patch.dict(os.environ, {"MK_TASK_DIR": os.path.join(self.d, "elsewhere")}):
            c2 = self.check()
        self.assertTrue(c2["ok"], c2["problems"])

    def test_without_a_legacy_locator_nothing_new_is_recorded(self):
        for f in ("mk_adapter.py", "mk_stage_norm.py"):
            p = os.path.join(self.ks, f)
            with open(p) as fh:
                src = fh.read()
            TH._w(p, HB.rewrite_locator(src)[0])
        sha = self.install_winner()
        r = self.packed()
        self.assertEqual(r["kernel_src_sha256"], sha)
        self.assertNotIn("delivery_rewrite", r)
        for f in ("ut_result.json", "handback.json"):
            doc = TH._r(os.path.join(self.out, f))
            self.assertNotIn("delivery_rewrite", doc)
            self.assertNotIn("gated_kernel_src_sha256", doc)
        self.assertEqual(FG.tree_sha(os.path.join(self.out, "kernel_src")), sha)
        self.assertTrue(self.check()["ok"])

    def test_local_module_loaded_from_outside_the_flat_dir_fails(self):
        """negative control of the 'outside' check: stage_norm resolves from a dir that is not the delivered copy
        (here the adapter loads it by path; no sys.path change, no _KS, so only this check can catch it)."""
        elsewhere = os.path.join(self.d, "elsewhere")
        TH._w(os.path.join(elsewhere, "stage_norm.py"), "NORM = 1\n")
        for f in ("mk_adapter.py", "mk_stage_norm.py"):
            p = os.path.join(self.ks, f)
            with open(p) as fh:
                src = fh.read()
            TH._w(p, HB.rewrite_locator(src)[0])
        ad = os.path.join(self.ks, "mk_adapter.py")
        with open(ad) as fh:
            src = fh.read()
        TH._w(ad, src + ("\nimport importlib.util as _u  # noqa: E402\n"
                         f"_s = _u.spec_from_file_location('stage_norm', {os.path.join(elsewhere, 'stage_norm.py')!r})\n"
                         "_m = _u.module_from_spec(_s)\nsys.modules['stage_norm'] = _m\n_s.loader.exec_module(_m)\n"))
        self.install_winner()
        self.packed()
        c = self.check()
        self.assertFalse(c["ok"])
        p = " ".join(c["problems"])
        self.assertIn("flat import: local module stage_norm was loaded from "
                      f"{os.path.join(elsewhere, 'stage_norm.py')}, not from the delivered kernel_src", p)
        self.assertEqual(c["flat_import"]["outside"], {"stage_norm": os.path.join(elsewhere, "stage_norm.py")})
        self.assertNotIn("not the canonical", p)               # nothing else in the tree is wrong
        self.assertNotIn("._KS is", p)
        fl = HB.flat_import(self.out, self.meta["candidate_bind"], self.meta["layer_kind"])
        self.assertIn("stage_norm", fl["record"]["outside"])
        self.assertTrue(any(x.startswith("flat import: local module stage_norm was loaded from ")
                            for x in fl["problems"]), fl)

    def test_tampering_with_a_rewritten_file_fails(self):
        self.packed()
        ad = os.path.join(self.out, "kernel_src", "mk_adapter.py")
        orig = open(ad).read()
        # (1) the locator itself changed after pack: reverts fine, but re-applying the rule does not give it
        TH._w(ad, orig.replace('os.path.dirname(_HERE), "kernel_src"))', 'os.path.dirname(_HERE), "kernel_srcX"))'))
        self.rehash()
        p = self.problems()
        self.assertIn("re-applying k2_locate/1", p)
        self.assertIn("after_sha256", p)
        # (2) code outside the locator changed: the reverted file is not the gated one
        TH._w(ad, orig + "X = 1\n")
        self.rehash()
        p = self.problems()
        self.assertIn("does not hash to before_sha256", p)
        # (3) the recorded original forged along with its hash: the reverted tree is not the gated tree
        TH._w(ad, orig)
        ut = TH._r(os.path.join(self.out, "ut_result.json"))
        dr = json.loads(json.dumps(ut["delivery_rewrite"]))
        rec = dr["files"]["mk_adapter.py"]
        # another legacy form (the freeze stub's): the rule maps it to the same bytes, so only the tree sha tells
        rec["original"][0]["text"] = ('_KS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '
                                      '"kernel_src")\n')
        rec["before_sha256"] = HB._text_sha(HB.revert_locator(orig, rec["original"]))
        self.rehash({"delivery_rewrite": dr})
        p = self.problems()
        self.assertIn("not the gated", p)
        # (4) the records dropped: the gate checked the gated sha, not the delivered one
        ut.pop("delivery_rewrite")
        ut.pop("gated_kernel_src_sha256")
        TH._w(os.path.join(self.out, "ut_result.json"), ut)
        self.rehash()
        p = self.problems()
        self.assertIn("the handback's kernel_src is", p)
        self.assertNotIn("delivery_rewrite", p)

    def test_manifest_and_ut_result_records_must_agree(self):
        self.packed()
        p = os.path.join(self.out, "handback.json")
        man = TH._r(p)
        man["gated_kernel_src_sha256"] = "0" * 64
        TH._w(p, man)
        self.assertIn("differ from ut_result.json's", self.problems())

    def test_a_handback_packed_before_k2_fails_check(self):
        """the legacy locator is left in place (as pack did before K2): the AST rule and the flat import catch it."""
        self.packed()
        for f in ("mk_adapter.py", "mk_stage_norm.py"):
            shutil.copy2(os.path.join(self.ks, f), os.path.join(self.out, "kernel_src", f))
        ut = TH._r(os.path.join(self.out, "ut_result.json"))
        for k in ("delivery_rewrite", "gated_kernel_src_sha256"):
            ut.pop(k)
        TH._w(os.path.join(self.out, "ut_result.json"), ut)
        self.rehash()
        c = self.check()
        p = " ".join(c["problems"])
        self.assertIn("kernel_src/mk_adapter.py:8: module-level sys.path.insert is not the canonical", p)
        self.assertIn("kernel_src/mk_stage_norm.py:10: module-level sys.path.insert", p)
        self.assertIn("flat import: mk_adapter._KS is '<tmp>/kernel_src', not the dir it was loaded from", p)
        self.assertNotIn("ut_result.json gate", p)            # the gate verdict itself still binds this tree

    def test_unrecognised_sys_path_change_is_a_pack_warning_and_a_check_problem(self):
        p = os.path.join(self.ks, "mk_stage_norm.py")
        TH._w(p, open(p).read() + "sys.path.append('/opt/kernels')\n")
        self.install_winner()
        r = self.packed()
        self.assertRegex(" ".join(r["warnings"]),
                         r"pack: kernel_src/mk_stage_norm.py:\d+: module-level sys.path.append is not the canonical")
        self.assertRegex(self.problems(), r"kernel_src/mk_stage_norm.py:\d+: module-level sys.path.append")

    def test_gpu_check_repeats_the_flat_import_through_its_hook(self):
        self.packed()
        meta = TH._r(os.path.join(self.task, "meta.json"))
        support = TH._r(os.path.join(self.out, "support.json"))
        ok = {"correctness": "PASS"}, {"ok": True, "launches_per_layer": 1}
        run, gate = (lambda d, log: dict(ok[0], log=log)), (lambda d, out: ok[1])
        work = os.path.join(self.d, "gpu_work")
        r = HB.gpu_check(self.out, self.task, meta, support, work, run=run, gate=gate)
        self.assertNotIn("flat_import", r)                    # runs replaced, no hook: skipped
        seen = []

        def flat():
            seen.append(1)
            return {"problems": ["gpu flat import: mk_csa: ImportError: x"], "warnings": [], "record": {"m": 1}}
        r = HB.gpu_check(self.out, self.task, meta, support, work, run=run, gate=gate, flat=flat)
        self.assertEqual((seen, r["flat_import"]), ([1], {"m": 1}))
        self.assertEqual(r["problems"], ["gpu flat import: mk_csa: ImportError: x"])
        # the real hook, nothing stubbed: here (no torch / flydsl / toyfw) the kernel module cannot import
        real = HB.flat_import(self.out, meta["candidate_bind"], meta["layer_kind"], stubs=False)
        self.assertEqual(real["record"]["stubbed"], [])
        self.assertTrue(any(x.startswith("gpu flat import: mk_adapter: ") for x in real["problems"]), real)
        self.assertFalse(any("_KS" in x for x in real["problems"]), real["problems"])


class FlatImportLocalMissingTest(unittest.TestCase):
    """An adapter that imports a local module at top level with no locator (it relies on something else having put
    the dir on sys.path): a warning on the CPU (stubs), a problem in the --gpu flat import (real env)."""

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="mk_k2_missing_")
        self.addCleanup(shutil.rmtree, self.d, ignore_errors=True)
        self.bind = {"file": "kernel_src/mk_adapter.py", "impl_module": "mk_adapter"}

    def handback(self, adapter):
        hb = os.path.join(self.d, "hb")
        shutil.rmtree(hb, ignore_errors=True)
        _w(os.path.join(hb, "kernel_src", "mk_adapter.py"), adapter)
        _w(os.path.join(hb, "kernel_src", "mk_helper.py"), "X = 1\n")
        return hb

    def test_local_module_not_found(self):
        hb = self.handback('"""adapter, no locator"""\nfrom mk_helper import X  # noqa: F401\n')
        self.assertEqual(HB.locator_problems(HB._read_text(os.path.join(hb, "kernel_src", "mk_adapter.py")), "x.py"), [])
        gpu = HB.flat_import(hb, self.bind, "toy", stubs=False)
        self.assertEqual(gpu["record"]["stubbed"], [])
        self.assertTrue(any(x.startswith("gpu flat import: mk_adapter: local module mk_helper not found")
                            for x in gpu["problems"]), gpu)
        cpu = HB.flat_import(hb, self.bind, "toy", stubs=True)
        self.assertEqual(cpu["problems"], [])
        self.assertTrue(any(x.startswith("flat import: mk_adapter: local module mk_helper not found")
                            for x in cpu["warnings"]), cpu)
        # control: the adapter finds its own dir -> nothing to report in either mode
        hb = self.handback('"""adapter"""\nimport os\nimport sys\n'
                           'sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n'
                           'from mk_helper import X  # noqa: E402,F401\n')
        for stubs in (False, True):
            got = HB.flat_import(hb, self.bind, "toy", stubs=stubs)
            self.assertEqual((got["problems"], got["warnings"]), ([], []), (stubs, got))


class InitPyFlatTest(TH.HandbackBase):
    def test_init_py_in_a_flat_install_uses_its_own_dir(self):
        src = HB.init_py(TH.KIND)
        self.assertIn("def prepare(ctx):\n    if _KS not in sys.path:\n        sys.path.insert(0, _KS)\n", src)
        flat = os.path.join(self.d, "flat_install")
        TH._w(os.path.join(flat, f"mk_{TH.KIND}.py"), "def prepare(ctx):\n    return ('flat', ctx)\n")
        TH._w(os.path.join(flat, "init.py"), src)
        ns = {"__file__": os.path.join(flat, "init.py")}
        exec(compile(src, ns["__file__"], "exec"), ns)
        try:
            self.assertEqual(ns["_KS"], flat)
            self.assertEqual(ns["prepare"](3), ("flat", 3))
        finally:
            sys.modules.pop(f"mk_{TH.KIND}", None)
            sys.path.remove(flat)
        # the handback layout: kernel_src/ next to init.py, as before
        hb = os.path.join(self.d, "hb")
        os.makedirs(os.path.join(hb, "kernel_src"))
        ns = {"__file__": os.path.join(hb, "init.py")}
        exec(compile(src, ns["__file__"], "exec"), ns)
        self.assertEqual(ns["_KS"], os.path.join(hb, "kernel_src"))
        self.assertEqual(HB.init_py(TH.KIND, desc=True).count("def prepare(ctx):\n    if _KS not in sys.path:"), 1)
        self.assertIn('os.path.join(os.path.dirname(_KS), "support.json")', HB.init_py(TH.KIND, desc=True))


class FlatSupportJsonTest(MG.GuardBase):
    """init.py (desc shim pick) and mk_runtime.guard (load_spec) read the same support.json in both layouts:
    dirname(_KS) -- next to kernel_src/ in the handback, the flat dir's parent in a flat install."""

    def init_reads(self, ks_dir):
        """The support.json path a desc init.py placed in ``ks_dir`` opens (its _KS is checked too)."""
        src = HB.init_py(TH.KIND, desc=True)
        here = os.path.dirname(ks_dir) if os.path.basename(ks_dir) == "kernel_src" else ks_dir
        TH._w(os.path.join(here, "init.py"), src)
        seen = []

        class Opened(Exception):
            pass

        def fake_open(path, *a, **k):
            seen.append(path)
            raise Opened(path)
        ns = {"__file__": os.path.join(here, "init.py"), "open": fake_open}
        exec(compile(src, ns["__file__"], "exec"), ns)
        self.assertEqual(ns["_KS"], ks_dir)
        with self.assertRaises(Opened):
            ns["_desc_shim"]()
        return seen[0]

    def support(self, ks):
        kvl = MG._r(os.path.join(ks, "mk_kv_layout.json"))
        tens = MG._r(os.path.join(ks, "mk_guard.json"))["tensors"]
        return {"phases": ["decode"], "framework": dict(MG.SGL_FW),
                "kv_layout": dict({k: v for k, v in kvl.items() if k != "why"}, runtime_check=tens)}

    def spec(self, ks):
        MG.G.reset()
        return MG.G.load_spec(ks)

    def test_flat_install_reads_support_json_next_to_the_flat_dir(self):
        ks = self.sgl_ks()
        sup = self.support(ks)
        parent = os.path.join(self.d, "deploy")
        flat = os.path.join(parent, "mk_sgl")
        shutil.copytree(ks, flat)
        # the flat layout rule: support.json in the flat dir's parent -- the guard's and init.py's file
        MG._w(os.path.join(parent, "support.json"), sup)
        self.assertEqual(self.init_reads(flat), os.path.join(parent, "support.json"))
        sp = self.spec(flat)
        self.assertEqual((sp["support"], sp["problems"]), (True, []))
        # negative control: a framework stamp that disagrees with mk_guard.json is a spec problem (refusal)
        MG._w(os.path.join(parent, "support.json"),
              dict(sup, framework=dict(MG.SGL_FW, version="0.5.23.dev20261126+g512127045d")))
        self.assertIn("support.json framework.version", " ".join(self.spec(flat)["problems"]))
        self.assertEqual(self.init_reads(flat), os.path.join(parent, "support.json"))
        # a support.json inside the flat dir is read by neither (never one file for init.py, another for the guard)
        os.remove(os.path.join(parent, "support.json"))
        MG._w(os.path.join(flat, "support.json"), dict(sup, framework=dict(MG.SGL_FW, version="0")))
        sp = self.spec(flat)
        self.assertEqual((sp["support"], sp["problems"]), (False, []))
        self.assertEqual(self.init_reads(flat), os.path.join(parent, "support.json"))

    def test_handback_layout_unchanged(self):
        ks = self.sgl_ks()
        hb = os.path.dirname(ks)
        sup = self.support(ks)
        MG._w(os.path.join(hb, "support.json"), sup)
        self.assertEqual(self.init_reads(ks), os.path.join(hb, "support.json"))
        sp = self.spec(ks)
        self.assertEqual((sp["support"], sp["problems"]), (True, []))
        MG._w(os.path.join(hb, "support.json"),
              dict(sup, framework=dict(MG.SGL_FW, version="0.5.23.dev20261126+g512127045d")))
        self.assertIn("support.json framework.version", " ".join(self.spec(ks)["problems"]))


if __name__ == "__main__":
    unittest.main()
