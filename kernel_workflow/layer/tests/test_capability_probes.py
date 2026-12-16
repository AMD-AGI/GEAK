"""U3.1: framework compatibility is keyed by capability probes, never by version numbers, and every alternative the
harness accepts is declared in VLLM_READS / SGLANG_READS (DESIGN.md §7; format in scripts/framework_reads.py).

CPU only, static (AST): no vLLM / SGLang needed. The in-image resolution of the declared alternatives is
tests/test_vllm_reads.py::VllmReadsTest and tests/test_frameworks_sglang_image.py.
"""

import ast
import os
import re
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_LAYER = os.path.dirname(_HERE)
_SCRIPTS = os.path.join(_LAYER, "scripts")
_RUNTIME = os.path.join(_LAYER, "runtime", "mk_runtime")
sys.path.insert(0, _SCRIPTS)

import framework_reads as FR  # noqa: E402

# Version-keyed branches that are allowed, with why (file -> [(source fragment, reason)]). Only Python-language /
# stdlib checks: a framework API is probed, never dated.
ALLOWED_VERSION_BRANCHES = {
    "fuse_gate.py": [("sys.version_info >= (3, 12)",
                      "shutil.rmtree onexc (3.12+) vs onerror: a Python stdlib signature, not a framework API")],
}
_VERSION_LITERAL = re.compile(r"""['"]v?\d+\.\d+""")
# An expression that reads a version: importlib.metadata.version(...), __version__ / __version_tuple__, version_info.
_VERSION_READ = re.compile(r"\bversion\(|version_tuple|__version__|version_info")
_ORDERING = (ast.Lt, ast.LtE, ast.Gt, ast.GtE)


def _int_tuple(node):
    return (isinstance(node, ast.Tuple) and len(node.elts) >= 2
            and all(isinstance(e, ast.Constant) and type(e.value) is int for e in node.elts))


def _version_names(tree, src):
    """Names assigned (anywhere in the module) from an expression that reads a version."""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None \
                and _VERSION_READ.search(ast.get_source_segment(src, node.value) or ""):
            for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                out.update(n.id for n in ast.walk(t) if isinstance(n, ast.Name))
    return out


def _compare_keys_on_a_version(node, src, vnames):
    """A comparison that orders / matches a version: it reads ``metadata.version(...)`` or a version tuple, compares
    a ``ver``-named value or a version-holding variable with a tuple of ints, or orders a version-holding variable."""
    seg = ast.get_source_segment(src, node) or ""
    if re.search(r"metadata\.version\(|version_tuple", seg):
        return True
    sides = [node.left] + list(node.comparators)
    used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} & vnames
    for i, side in enumerate(sides):
        if _int_tuple(side):
            other = " ".join(ast.get_source_segment(src, x) or "" for j, x in enumerate(sides) if j != i)
            if re.search(r"ver", other, re.I) or used:
                return True
    if used and any(isinstance(s, ast.Constant) and isinstance(s.value, str) and _VERSION_LITERAL.match(repr(s.value))
                    for s in sides):
        return True       # a version-holding variable matched against a dotted-number string
    return bool(used) and any(isinstance(op, _ORDERING) for op in node.ops)


def _version_branches(path):
    """Source fragments of comparisons / startswith calls / version-parsing imports in ``path`` that key on a
    version: ``sys.version_info``, ``__version__``, ``packaging.version`` / ``LooseVersion`` / ``parse_version``,
    a ``version`` value compared with a dotted-number literal, ``importlib.metadata.version(...)`` or a version
    tuple in a comparison, a tuple of ints compared with a ``ver``-named value, or a variable assigned from a version
    read and then ordered / compared with an int tuple."""
    with open(path) as fh:
        src = fh.read()
    tree = ast.parse(src, filename=path)
    vnames = _version_names(tree, src)
    out = []
    for node in ast.walk(tree):
        seg = None
        if isinstance(node, ast.Compare):
            seg = ast.get_source_segment(src, node) or ""
            if _compare_keys_on_a_version(node, src, vnames):
                out.append(seg)
                continue
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr in ("startswith", "endswith")):
            seg = ast.get_source_segment(src, node) or ""
            recv = {n.id for n in ast.walk(node.func.value) if isinstance(n, ast.Name)}
            if recv & vnames and _VERSION_LITERAL.search(seg):
                out.append(seg)       # a version-holding variable matched by prefix / suffix
                continue
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
            if any(n and (n.startswith("packaging") or n in ("LooseVersion", "parse_version", "StrictVersion"))
                   for n in names):
                out.append(ast.get_source_segment(src, node))
            continue
        if not seg:
            continue
        low = seg.lower()
        if ("version_info" in seg or "__version__" in seg
                or ("version" in low and _VERSION_LITERAL.search(seg))):
            out.append(seg)
    return out


class NoVersionBranchingTest(unittest.TestCase):
    def test_no_framework_behaviour_is_keyed_on_a_version_number(self):
        files = [os.path.join(_SCRIPTS, f) for f in sorted(os.listdir(_SCRIPTS)) if f.endswith(".py")]
        files += [os.path.join(_RUNTIME, f) for f in sorted(os.listdir(_RUNTIME)) if f.endswith(".py")]
        # W1: the desc shims (layer/shims/<framework>/<family>.py) are framework readers too
        shims = os.path.join(_LAYER, "shims")
        files += [os.path.join(d, f) for d, _, fs in sorted(os.walk(shims)) for f in sorted(fs) if f.endswith(".py")]
        self.assertTrue(any(os.sep + "shims" + os.sep in p for p in files), "no desc shim scanned")
        found = {}
        for p in files:
            got = _version_branches(p)
            allowed = {frag for frag, _ in ALLOWED_VERSION_BRANCHES.get(os.path.basename(p), [])}
            bad = [g for g in got if not any(a in g for a in allowed)]
            if bad:
                found[os.path.relpath(p, _LAYER)] = bad
        self.assertEqual(found, {}, "a version-keyed branch: probe the capability instead (hasattr / "
                                    "inspect.signature / try-import / declared field) and declare it in *_READS")

    def test_the_scanner_catches_the_patterns(self):
        import tempfile
        src = ("import sys\n"
               "from packaging.version import Version\n"
               "if sys.version_info < (3, 11): pass\n"
               "if vllm.__version__ >= '0.33': pass\n"
               "ok = installed_version.startswith('0.34')\n"
               "if hasattr(m, 'get_kv_cache_config'): pass\n"
               "same = have_version == want_version\n"
               "if tuple(int(x) for x in metadata.version('vllm').split('.')[:2]) >= (0, 33): pass\n"
               "v = vllm.version.__version_tuple__\n"
               "if v >= (0, 33): pass\n"
               "w = importlib.metadata.version('sglang')\n"
               "if w > floor: pass\n"
               "if ver[:2] == (0, 5): pass\n"
               "n = len(xs)\n"
               "if n >= 3 and (a, b) == (1, 2): pass\n"
               "stamp, how = metadata.version(name), 'importlib.metadata'\n"
               "same2 = stamp == recorded\n"
               "pv = metadata.version('sglang')\n"
               "if pv.startswith('0.5'): pass\n"
               "if pv == '0.11.0': pass\n"
               "if pv != '0.12': pass\n")
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
            fh.write(src)
        try:
            got = _version_branches(fh.name)
        finally:
            os.unlink(fh.name)
        self.assertEqual(len(got), 11, got)
        for frag in ("metadata.version('vllm')", "v >= (0, 33)", "w > floor", "ver[:2] == (0, 5)",
                     "pv.startswith('0.5')", "pv == '0.11.0'", "pv != '0.12'"):
            self.assertTrue(any(frag in g for g in got), (frag, got))
        self.assertFalse(any("stamp == recorded" in g or "(a, b)" in g for g in got), got)

    def test_the_allowed_branches_still_exist(self):
        for f, items in ALLOWED_VERSION_BRANCHES.items():
            with open(os.path.join(_SCRIPTS, f)) as fh:
                text = fh.read()
            for frag, _ in items:
                self.assertIn(frag, text, f"{f}: drop the stale allowance {frag!r}")


def _reads_dicts(path, var):
    with open(path) as fh:
        tree = ast.parse(fh.read(), filename=path)
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and (node.targets[0].id == var or node.targets[0].id.startswith(var + "_"))
                and isinstance(node.value, ast.Dict)):
            yield node.targets[0].id, node.value


class DeclaredAlternativesTest(unittest.TestCase):
    def test_no_reads_dict_repeats_a_module_key(self):
        """A repeated key in a dict literal silently drops the earlier list."""
        dup = []
        for fw, var in FR.READS_VAR.items():
            for f in FR.READERS[fw]:
                for name, d in _reads_dicts(os.path.join(_SCRIPTS, f), var):
                    keys = [k.value for k in d.keys]
                    dup += [f"{f}:{name}:{k}" for k in sorted(set(keys)) if keys.count(k) > 1]
        self.assertEqual(dup, [])

    def _per_file(self, fw):
        return FR.declared(fw, _SCRIPTS)[1]

    def test_vllm_kv_shims_declare_every_branch(self):
        kv = self._per_file("vllm")["layer_capture.py"]
        old = "vllm.v1.worker.gpu.attn_utils:get_kv_cache_spec"
        for m, e in (("vllm.v1.worker.utils", ("AttentionGroup.create_metadata_builders(kv_cache_group)",
                                               "AttentionGroup.create_metadata_builders")),
                     ("vllm.v1.worker.utils", ("customize_layer_config(layer_config, layer_name)", old)),
                     ("vllm.v1.kv_cache_interface", ("KVCacheLayerConfig.spec", old)),
                     ("vllm.v1.kv_cache_interface", ("KVCacheGroup.from_layers", old)),
                     ("vllm.v1.kv_cache_interface", ("KVCacheGroup.uses_slot_mapping", None)),
                     ("vllm.v1.core.single_type_kv_cache_manager",
                      ("SlidingWindowManager.Params.sliding_window", old))):
            self.assertIn(e, kv[m], (m, e))
        # the optional / paired entries leave the pre-shim (8dabd1e6) name set unchanged
        era = FR.oldest(kv)
        self.assertNotIn("vllm.v1.core.single_type_kv_cache_manager", era)
        self.assertEqual(era["vllm.v1.worker.gpu.attn_utils"], ["get_kv_cache_spec", "customize_attention_spec"])

    def test_sglang_eager_and_server_args_alternatives_are_declared(self):
        per = self._per_file("sglang")
        fw = per["frameworks.py"]["sglang.srt.server_args"]
        self.assertIn((..., "ServerArgs.add_cli_args[--disable-decode-cuda-graph --disable-prefill-cuda-graph]",
                       "ServerArgs.add_cli_args[--disable-cuda-graph]"), fw)
        cs = per["cases_sglang.py"]["sglang.srt.server_args"]
        self.assertIn(("ServerArgs.__struct_fields__", "ServerArgs.__dataclass_fields__", None), cs)
        # eager_kwargs keeps the global field while it exists: oldest-preferred (probes reports the branch taken)
        self.assertIn((..., "ServerArgs.disable_decode_cuda_graph", "ServerArgs.disable_cuda_graph"), cs)
        self.assertIn((..., "ServerArgs.disable_prefill_cuda_graph", "ServerArgs.disable_cuda_graph"), cs)

    def test_the_eager_flag_constants_match_the_declared_cli_alternatives(self):
        """frameworks.sglang_eager_flags probes exactly the flags SGLANG_READS_EAGER declares."""
        import frameworks as F
        cli = [e for e in self._per_file("sglang")["frameworks.py"]["sglang.srt.server_args"]
               if isinstance(e, tuple) and "[" in FR.alternatives(e)[0]][0]
        self.assertTrue(FR.prefers_oldest(cli), "sglang_eager_flags keeps the legacy flag while it is accepted")
        flags = [a.partition("[")[2].rstrip("]").split() for a in FR.alternatives(cli)]
        self.assertEqual(flags, [list(F.SGL_PHASE_EAGER), list(F.SGL_LEGACY_EAGER)])

    def test_probes_report_the_branch_the_sglang_shims_take(self):
        """On a launcher with only the legacy switch, only the per-phase pair, or both (the old image vr-sgl-old and
        the new one both offer both), framework_reads.probes names exactly the flags sglang_eager_flags returns and
        the field eager_kwargs sets."""
        import argparse
        import dataclasses
        import types
        import cases_sglang as CS
        import frameworks as F

        class Removed(argparse.Action):
            def __call__(self, parser, ns, values, option_string=None):
                parser.error("--disable-cuda-graph was removed")

        def launcher(legacy, phase):
            fields = (["disable_cuda_graph"] if legacy else []) + \
                     (["disable_decode_cuda_graph", "disable_prefill_cuda_graph"] if phase else [])

            @dataclasses.dataclass
            class ServerArgs:
                model_path: str = ""

                @staticmethod
                def add_cli_args(p):
                    p.add_argument("--model-path", required=True)
                    if legacy:
                        p.add_argument("--disable-cuda-graph", action="store_true")
                    else:
                        p.add_argument("--disable-cuda-graph", nargs=0, action=Removed)
                    if phase:
                        p.add_argument("--disable-decode-cuda-graph", action="store_true")
                        p.add_argument("--disable-prefill-cuda-graph", action="store_true")
            for f in fields:          # class defaults (Python 3.14 annotations are not a mutable dict to extend)
                setattr(ServerArgs, f, False)
            return ServerArgs, fields

        per = self._per_file("sglang")
        reads = {"sglang.srt.server_args": [e for e in per["frameworks.py"]["sglang.srt.server_args"] +
                                            per["cases_sglang.py"]["sglang.srt.server_args"]
                                            if FR.prefers_oldest(e)]}
        self.assertEqual(len(reads["sglang.srt.server_args"]), 3)
        for legacy, phase in ((True, False), (False, True), (True, True)):
            cls, fields = launcher(legacy, phase)
            mod = types.ModuleType("sglang.srt.server_args")
            mod.ServerArgs = cls

            def imp(name, mod=mod):
                if name == "sglang.srt.server_args":
                    return mod
                raise ModuleNotFoundError(name)
            got = FR.probes(reads, imp)
            p = argparse.ArgumentParser(add_help=False)
            cls.add_cli_args(p)
            flags = F.sglang_eager_flags(p)
            cli = got[0]["chosen"]
            self.assertEqual(cli.partition("[")[2].rstrip("]").split(), flags, (legacy, phase))
            kw = CS.eager_kwargs(set(fields))
            for g in got[1:]:
                self.assertIn(g["chosen"].split(".", 1)[1], kw, (legacy, phase, g))



class ShimReadsTest(unittest.TestCase):
    """fw_port B moved the framework-interface code into the shims fw_vllm.py / fw_sglang.py (the older files keep
    delegations, and the capability alternatives stay declared there). The shims are READERS, and every framework
    import they make -- guarded ones too, which the per-file undeclared-import rule skips -- is in the inventory."""

    SHIMS = {"vllm": "fw_vllm.py", "sglang": "fw_sglang.py"}

    def test_the_shims_are_readers(self):
        for fw, f in self.SHIMS.items():
            self.assertIn(f, FR.READERS[fw])
            self.assertTrue(FR.declared(fw, _SCRIPTS)[1].get(f), f"{f} declares no {FR.READS_VAR[fw]}")

    def test_every_shim_import_is_in_the_inventory(self):
        for fw, f in self.SHIMS.items():
            merged, _ = FR.declared(fw, _SCRIPTS)
            names = {(m, d) for mod, es in merged.items() for e in es for m, d in FR.entry_names(mod, e)}
            names |= {(m, ".".join(d.split(".")[:i])) for m, d in list(names) for i in range(1, d.count(".") + 1)}
            bad = []
            for imp in FR.import_scan(os.path.join(_SCRIPTS, f), FR.PACKAGE[fw]):
                if imp["name"]:
                    ok = (imp["module"], imp["name"]) in names or f"{imp['module']}.{imp['name']}" in merged
                else:
                    ok = imp["module"] in merged or imp["module"] == FR.PACKAGE[fw]
                if not ok:
                    bad.append(f"{f}:{imp['line']} {imp['module']}:{imp['name']}")
            self.assertEqual(bad, [], fw)

    def test_the_scan_sees_the_shim_import_helpers(self):
        import tempfile
        src = ("import importlib\n"
               "def _mod(name): return importlib.import_module(name)\n"
               "def a(): return _mod('vllm.brand_new.mod').Thing\n"
               "def b(): return _vllm_mod('vllm.other.mod')\n"
               "def c(): return importlib.import_module('vllm.third.mod')\n")
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
            fh.write(src)
        try:
            got = {i["module"] for i in FR.import_scan(fh.name, "vllm")}
        finally:
            os.unlink(fh.name)
        self.assertEqual(got, {"vllm.brand_new.mod", "vllm.other.mod", "vllm.third.mod"})

    def test_the_shim_capability_probes_are_declared_alternatives(self):
        # the branches only the shims probe (fw_port B): each is an optional probe, so probes() reports the branch
        want = {"vllm": ("vllm.v1.kv_cache_interface", ("SlidingWindowSpec",
                         "vllm.v1.core.single_type_kv_cache_manager:SlidingWindowManager.Params.sliding_window")),
                "sglang": ("sglang.srt.layers.layer_boundary.residual.stream", ("ResidualStream",))}
        for fw, (mod, alts) in want.items():
            entries = FR.declared(fw, _SCRIPTS)[1][self.SHIMS[fw]].get(mod, [])
            self.assertTrue(any(FR.is_optional(e) and tuple(FR.alternatives(e)) == alts for e in entries),
                            (fw, mod, entries))


if __name__ == "__main__":
    unittest.main()
